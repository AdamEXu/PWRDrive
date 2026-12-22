"""Export a trained YOLO11 to the TFLite layout that PhotonVision's TFLiteJNI reads on a Rubik Pi 3, without Qualcomm's cloud.

    <export venv>/bin/python train/export_rubik.py runs/train3/main/r23all_yolo11s_s0/weights/best.pt runs/train3/export/s.tflite \
        --manifest train/calibration/r2all_s0_real429.txt

PhotonVision's own notebook sends the model to Qualcomm AI Hub. This writes the same inputs and outputs locally:
image [1, 640, 640, 3] RGB, boxes [1, 8400, 4] as corners in pixels, scores [1, 8400], class_idx [1, 8400], in that order.
The venv needs tensorflow, tf-keras, onnx, onnx2tf, onnxsim, onnx-graphsurgeon, sng4onnx, ai-edge-litert, torch and ultralytics.

INT8 calibrates on the images of a calibration.py manifest, whose hashes must match. Weights are per channel unless
--per-tensor. --float keeps more of the network in floating point on the CPU: first (the first convolution with its
activation), last (the last convolution of each output branch and everything after it), box (all of the box branch
after the neck) and scores (all of the score branch after the neck). Inputs and outputs stay bytes either way.
--fp16 writes a float16-weight / float32-I/O candidate (no calibration needed); --float-only writes float32 only.
Every written .tflite gets a complete <file>.meta.json sidecar with hashes, tensor layouts/scales, op breakdown and versions.
"""

import argparse
import copy
import hashlib
import json
import os
import platform
import shutil
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import ai_edge_litert  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import onnx  # noqa: E402
import onnx2tf  # noqa: E402
import tensorflow as tf  # noqa: E402
import torch  # noqa: E402
import ultralytics  # noqa: E402
from ai_edge_litert.interpreter import Interpreter  # noqa: E402
from calibration import read as read_manifest  # noqa: E402
from tensorflow.lite.python import schema_py_generated as schema  # noqa: E402
from tensorflow.lite.tools import flatbuffer_utils  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.nn.modules import C2f  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402

SIZE = 640
TensorType = schema.TensorType
HERE = Path(__file__).resolve().parent
OPCODE_NAMES = {v: k for k, v in vars(schema.BuiltinOperator).items() if isinstance(v, int)}
TENSOR_TYPE_NAMES = {v: k for k, v in vars(TensorType).items() if isinstance(v, int)}


def letterbox(image):
    """As PhotonVision does it: linear resize and grey 128 bars."""
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    image = cv2.resize(image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_LINEAR)
    top, left = (SIZE - image.shape[0]) // 2, (SIZE - image.shape[1]) // 2
    out = np.full((SIZE, SIZE, 3), 128, np.uint8)
    out[top : top + image.shape[0], left : left + image.shape[1]] = image[..., ::-1]
    return out, scale, left, top


tf_split = tf.split


def split(value, num_or_size_splits, axis=0, num=None, name="split"):
    """onnx2tf gives the sizes as 64-bit integers, which TFLite cannot convert."""
    sizes = num_or_size_splits
    if not isinstance(sizes, int):
        sizes = tf.constant(np.asarray(sizes), tf.int32)
    return tf_split(value, sizes, axis, num, name)


class Corners(torch.nn.Module):
    """The network with corners clipped to the image, so that 8 bits cover 0 to 640 pixels and no more."""

    def __init__(self, model):
        super().__init__()
        self.body, self.head = model.model[:-1], model.model[-1]
        self.save = model.save
        shapes = [torch.zeros(1, 1, SIZE // int(s), SIZE // int(s)) for s in self.head.stride]
        anchors, strides = make_anchors(shapes, self.head.stride, 0.5)
        self.register_buffer("centres", (anchors * strides).T[None].repeat(1, 2, 1))
        self.register_buffer("steps", strides.T[None] * torch.tensor([-1, -1, 1, 1])[None, :, None])  # left, top, right, bottom

    def forward(self, x):
        kept = []
        for layer in self.body:
            if layer.f != -1:
                x = kept[layer.f] if isinstance(layer.f, int) else [x if j == -1 else kept[j] for j in layer.f]
            x = layer(x)
            kept.append(x if layer.i in self.save else None)
        raw = self.head.forward_head([kept[j] for j in self.head.f], self.head.cv2, self.head.cv3)
        boxes = (self.centres + self.head.dfl(raw["boxes"]) * self.steps).clamp(0, SIZE)
        scores = raw["scores"].sigmoid()
        return boxes.permute(0, 2, 1), scores.amax(1), scores.argmax(1)


class Deployed(tf.Module):
    def __init__(self, saved):
        super().__init__()
        self.loaded = tf.saved_model.load(str(saved))  # its variables die with it
        self.net = self.loaded.signatures["serving_default"]
        self.given = next(iter(self.net.structured_input_signature[1]))

    @tf.function(input_signature=[tf.TensorSpec([1, SIZE, SIZE, 3], tf.float32, name="image")])
    def run(self, image):
        out = list(self.net(**{self.given: image}).values())
        boxes = next(v for v in out if v.shape.rank == 3)
        scores = next(v for v in out if v.shape.rank == 2 and v.dtype.is_floating)
        classes = next(v for v in out if v.shape.rank == 2 and v.dtype.is_integer)
        return {"boxes": boxes, "scores": scores, "class_idx": tf.cast(classes, tf.uint8)}


def as_bytes(tensor, step):
    tensor.type, tensor.quantization = TensorType.UINT8, schema.QuantizationParametersT()
    tensor.quantization.scale, tensor.quantization.zeroPoint = [step], [0]


def opcode(model, builtin):
    for index, code in enumerate(model.operatorCodes):
        if code.builtinCode == builtin:
            return index
    code = schema.OperatorCodeT()
    code.builtinCode, code.deprecatedBuiltinCode, code.version = builtin, min(builtin, 127), 1
    model.operatorCodes.append(code)
    return len(model.operatorCodes) - 1


def give_bytes(model, graph):
    """Turn the float image, boxes and scores of a partly quantized model into bytes."""
    made_by = {out: op for op in graph.operators for out in op.outputs}
    quantize = next(op for op in graph.operators if kind(model, op) == schema.BuiltinOperator.QUANTIZE)
    first = next(op for op in graph.operators if graph.inputs[0] in op.inputs)
    if kind(model, first) != schema.BuiltinOperator.QUANTIZE:
        image = copy.deepcopy(graph.tensors[graph.inputs[0]])
        image.name = b"image_float"
        graph.tensors.append(image)
        for op in graph.operators:
            op.inputs = [len(graph.tensors) - 1 if i == graph.inputs[0] else i for i in op.inputs]
        step = copy.deepcopy(quantize)
        step.opcodeIndex = opcode(model, schema.BuiltinOperator.DEQUANTIZE)
        step.inputs, step.outputs = [graph.inputs[0]], [len(graph.tensors) - 1]
        graph.operators.insert(0, step)
    as_bytes(graph.tensors[graph.inputs[0]], 1 / 255)
    outputs = []
    for index in graph.outputs:
        tensor = graph.tensors[index]
        if tensor.type == TensorType.FLOAT32:
            boxes, source = len(tensor.shape) == 3, index
            last = made_by[index]
            if model.operatorCodes[last.opcodeIndex].builtinCode == schema.BuiltinOperator.DEQUANTIZE:
                source = last.inputs[0]
                graph.operators.remove(last)
            result = copy.deepcopy(tensor)
            result.name = b"boxes" if boxes else b"scores"
            as_bytes(result, SIZE / 255 if boxes else 1 / 256)
            graph.tensors.append(result)
            step = copy.deepcopy(quantize)
            step.inputs, step.outputs = [source], [len(graph.tensors) - 1]
            graph.operators.append(step)
            index = len(graph.tensors) - 1
        outputs.append(index)
    old = list(graph.outputs)
    graph.outputs = outputs
    for signature in model.signatureDefs or []:
        for entry in signature.outputs:
            entry.tensorIndex = outputs[old.index(entry.tensorIndex)]


def write(path, content, whole_bytes=False):
    """TFLiteJNI reads outputs by position: boxes, scores, classes. The converter picks its own order."""
    model = flatbuffer_utils.read_model_from_bytearray(bytearray(content))
    graph = model.subgraphs[0]
    if whole_bytes and graph.tensors[graph.inputs[0]].type != TensorType.UINT8:
        give_bytes(model, graph)

    def place(index):
        tensor = graph.tensors[index]
        scaled = tensor.quantization is not None and tensor.quantization.scale is not None
        return 0 if len(tensor.shape) == 3 else 2 if tensor.type == TensorType.UINT8 and not scaled else 1

    graph.outputs = sorted(graph.outputs, key=place)
    flatbuffer_utils.write_model(model, str(path))


def corner_steps(content):
    """Names of the steps from distances to clipped corners: everything after the last convolution that leads to the boxes."""
    graph = flatbuffer_utils.read_model_from_bytearray(bytearray(content)).subgraphs[0]
    made_by = {out: op for op in graph.operators for out in op.outputs}
    names, todo = [], [i for i in graph.outputs if len(graph.tensors[i].shape) == 3]
    while todo:
        op = made_by.get(todo.pop())
        if op is None or type(op.builtinOptions).__name__ == "Conv2DOptionsT":
            continue
        names += [graph.tensors[i].name.decode() for i in op.outputs]
        todo += list(op.inputs)
    return names


def calibration_batches(paths):
    for path in paths:
        image = cv2.imread(str(path))
        if image is None:
            raise SystemExit(f"cannot decode calibration image {path}")
        yield [letterbox(image)[0][None].astype(np.float32) / 255]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def graph_of(content):
    model = flatbuffer_utils.read_model_from_bytearray(bytearray(content))
    return model, model.subgraphs[0]


def kind(model, op):
    return model.operatorCodes[op.opcodeIndex].builtinCode


def output_names(graph, ops):
    return [graph.tensors[i].name.decode() for op in ops for i in op.outputs]


def first_layer(content):
    """The steps up to the activation of the first convolution."""
    model, graph = graph_of(content)
    ops, seen_conv = [], False
    for op in graph.operators:
        ops.append(op)
        seen_conv |= kind(model, op) == schema.BuiltinOperator.CONV_2D
        if seen_conv and kind(model, op) == schema.BuiltinOperator.MUL:
            return output_names(graph, ops)
    raise ValueError("no convolution with an activation")


def last_layers(content):
    """The last convolution before each output and everything after it."""
    model, graph = graph_of(content)
    made_by = {out: op for op in graph.operators for out in op.outputs}
    ops, todo = [], list(graph.outputs)
    while todo:
        op = made_by.get(todo.pop())
        if op is None or op in ops:
            continue
        ops.append(op)
        if kind(model, op) != schema.BuiltinOperator.CONV_2D:
            todo += list(op.inputs)
    return output_names(graph, ops)


def branch(content, boxes):
    """Every step whose results reach only the box output, or only the score and class outputs."""
    model, graph = graph_of(content)
    wanted = {i for i in graph.outputs if (len(graph.tensors[i].shape) == 3) == boxes}
    users = {}
    for op in graph.operators:
        for i in op.inputs:
            users.setdefault(i, []).append(op)
    inside = []
    for op in reversed(graph.operators):
        if all(i in wanted or (users.get(i) and all(user in inside for user in users[i])) for i in op.outputs):
            inside.append(op)
            wanted.update(op.outputs)
    return output_names(graph, inside)


def inspect_tflite(path):
    """Return tensor layout, quantization parameters, op counts and dtype breakdown for a TFLite file."""
    path = Path(path)
    model, graph = graph_of(path.read_bytes())
    by_dtype = Counter()
    by_op = Counter()
    for op in graph.operators:
        op_name = OPCODE_NAMES.get(kind(model, op), str(kind(model, op)))
        dtype_name = TENSOR_TYPE_NAMES.get(graph.tensors[op.outputs[0]].type, "UNKNOWN")
        by_dtype[dtype_name] += 1
        by_op[f"{op_name}:{dtype_name}"] += 1
    reader = Interpreter(str(path))
    def describe(details):
        return [
            {
                "name": d["name"],
                "shape": [int(x) for x in d["shape"]],
                "dtype": d["dtype"].__name__,
                "scale": float(d["quantization"][0]),
                "zero_point": int(d["quantization"][1]),
            }
            for d in details
        ]
    float_steps = by_dtype["FLOAT32"] + by_dtype["FLOAT16"]
    int8_steps = by_dtype["INT8"] + by_dtype["UINT8"]
    return {
        "size_bytes": path.stat().st_size,
        "input_size": SIZE,
        "steps": len(graph.operators),
        "float_steps": int(float_steps),
        "int8_steps": int(int8_steps),
        "op_counts_by_dtype": dict(sorted(by_dtype.items())),
        "op_breakdown": dict(by_op.most_common()),
        "inputs": describe(reader.get_input_details()),
        "outputs": describe(reader.get_output_details()),
    }


def tool_versions():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "tensorflow": tf.__version__,
        "onnx": onnx.__version__,
        "onnx2tf": onnx2tf.__version__,
        "ai_edge_litert": getattr(ai_edge_litert, "__version__", "unknown"),
    }


def detect_masking(weights_path, requested):
    if requested:
        return requested
    record = Path(weights_path).resolve().parent.parent / "masking"
    if record.exists():
        return record.read_text().strip()
    return "unmasked"


def write_meta(path, *, weights, manifest, calibration_images, quant_mode, whole, float_parts, per_tensor, arm, seed, masked):
    path = Path(path)
    info = inspect_tflite(path)
    meta = {
        "model": path.name,
        "model_sha256": sha256(path),
        "weights": str(weights),
        "weights_sha256": sha256(weights),
        "arm": arm,
        "seed": seed,
        "masked": detect_masking(weights, masked),
        "manifest": manifest.name if manifest else None,
        "manifest_sha256": sha256(manifest) if manifest else None,
        "calibration_images": int(calibration_images),
        "quantization_mode": quant_mode,
        "whole": bool(whole),
        "float": list(float_parts),
        "per_tensor": bool(per_tensor),
        **info,
        "tool_versions": tool_versions(),
    }
    Path(f"{path}.meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(
        f"{path.name}: {meta['size_bytes'] / 1e6:.2f} MB, {meta['quantization_mode']}, "
        f"{meta['float_steps']} float / {meta['int8_steps']} int8 of {meta['steps']} steps"
    )
    for tensor in meta["inputs"] + meta["outputs"]:
        print(" ", tensor["name"], tensor["shape"], tensor["dtype"], (tensor["scale"], tensor["zero_point"]))
    return meta


def load_calibration(manifest, data):
    manifest = Path(manifest).resolve()
    data = Path(data).resolve()
    return manifest, data, read_manifest(manifest, data)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--manifest", type=Path, help="calibration images, from calibration.py (required for INT8)")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r3", help="the folder the manifest's paths start from")
    p.add_argument("--also-float", action="store_true", help="also write <out>_float.tflite with its meta.json")
    p.add_argument("--fp16", action="store_true", help="export float16-weight / float32-I/O TFLite (no calibration)")
    p.add_argument("--float-only", action="store_true", help="export float32 TFLite only (no calibration)")
    p.add_argument("--whole", action="store_true", help="quantize every step, the box arithmetic too")
    p.add_argument("--float", nargs="*", default=[], choices=("first", "last", "box", "scores"), help="also keep these in floating point")
    p.add_argument("--per-tensor", action="store_true", help="one scale per weight tensor instead of per output channel")
    p.add_argument("--arm", help="training arm name recorded in the sidecar")
    p.add_argument("--seed", type=int, help="training seed recorded in the sidecar")
    p.add_argument("--masked", choices=("masked", "unmasked"), help="ignore.json masking state (auto-detected from run dir if omitted)")
    args = p.parse_args()

    if args.fp16 and args.float_only:
        p.error("--fp16 and --float-only are mutually exclusive")
    if (args.fp16 or args.float_only) and (args.whole or args.float or args.per_tensor):
        p.error("--fp16 / --float-only cannot be combined with INT8 flags (--whole, --float, --per-tensor)")
    args.data = args.data.resolve()
    if not (args.fp16 or args.float_only):
        if args.manifest is None:
            p.error("--manifest is required for INT8 export")
        args.manifest, args.data, calibration = load_calibration(args.manifest, args.data)
    else:
        args.manifest = None
        calibration = []

    model = Corners(YOLO(args.weights).model.fuse().eval().float())
    for module in model.modules():
        if isinstance(module, C2f):
            module.forward = module.forward_split  # onnx2tf mistakes the axis of chunk()
    tf.split = split
    work = Path(tempfile.mkdtemp())
    torch.onnx.export(
        model, torch.zeros(1, 3, SIZE, SIZE), str(work / "m.onnx"), opset_version=17, dynamo=False,
        input_names=["image"], output_names=["boxes", "scores", "class_idx"],
    )
    # onnx2tf compares layers on sample images, which it downloads unless this file is in the current folder.
    np.save(work / "calibration_image_sample_data_20x128x128x3_float32.npy", np.random.default_rng(0).random((20, 128, 128, 3), np.float32))
    args.weights, args.out = (path.resolve() for path in (args.weights, args.out))
    os.chdir(work)
    onnx2tf.convert(str(work / "m.onnx"), output_folder_path=str(work / "saved"), output_signaturedefs=True, non_verbose=True)
    module = Deployed(work / "saved")

    def converter():
        return tf.lite.TFLiteConverter.from_concrete_functions([module.run.get_concrete_function()], module)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    plain = converter().convert()
    if args.also_float:
        float_path = args.out.with_name(f"{args.out.stem}_float.tflite")
        write(float_path, plain)
        write_meta(
            float_path, weights=args.weights, manifest=None, calibration_images=0, quant_mode="fp32",
            whole=False, float_parts=[], per_tensor=False, arm=args.arm, seed=args.seed, masked=args.masked,
        )

    if args.float_only:
        write(args.out, plain)
        quant_mode = "fp32"
    elif args.fp16:
        fp16 = converter()
        fp16.optimizations = [tf.lite.Optimize.DEFAULT]
        fp16.target_spec.supported_types = [tf.float16]
        write(args.out, fp16.convert())
        quant_mode = "fp16"
    else:
        quantized = converter()
        quantized.optimizations = [tf.lite.Optimize.DEFAULT]
        quantized.representative_dataset = lambda: calibration_batches(calibration)
        quantized._experimental_disable_per_channel = args.per_tensor
        quantized.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8, tf.lite.OpsSet.TFLITE_BUILTINS]
        quantized.inference_input_type = quantized.inference_output_type = tf.uint8
        if args.whole:
            write(args.out, quantized.convert())
            quant_mode = "int8_whole"
        else:
            # In 8 bits these steps round to 3 to 5 pixels each, more than a far bumper is tall. They are a few thousand
            # additions, so they stay in floating point on the CPU and only the result is rounded, to 2.5 pixels.
            kept = {"first": first_layer, "last": last_layers, "box": lambda c: branch(c, True), "scores": lambda c: branch(c, False)}
            names = corner_steps(plain) + [name for part in args.float for name in kept[part](plain)]
            options = tf.lite.experimental.QuantizationDebugOptions(denylisted_nodes=sorted(set(names)))
            debugger = tf.lite.experimental.QuantizationDebugger(
                converter=quantized, debug_dataset=quantized.representative_dataset, debug_options=options
            )
            write(args.out, debugger.get_nondebug_quantized_model(), whole_bytes=True)
            quant_mode = "int8_mixed"
    shutil.rmtree(work)

    write_meta(
        args.out, weights=args.weights, manifest=args.manifest, calibration_images=len(calibration),
        quant_mode=quant_mode, whole=args.whole, float_parts=args.float, per_tensor=args.per_tensor,
        arm=args.arm, seed=args.seed, masked=args.masked,
    )


if __name__ == "__main__":
    main()
