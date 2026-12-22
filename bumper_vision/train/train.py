"""Train one arm for a fixed number of steps on MPS. Run inside train/.venv. Continues an interrupted run.

    .venv/bin/python train.py real --seed 0 --epochs 32 --project ../runs/train2/main

The regions in the dataset's ignore.json count neither for nor against the model, as in score.py: the loss leaves out
their class's score at anchors inside them or whose box lies mostly inside them, validation scores with score.py on the
square images the robot sees, and best.pt is the epoch with the highest mAP50-95 so scored. --unmasked trains on them
as background, as runs before this did; validation stays masked and also logs Ultralytics' own numbers as stock/.
"""

import argparse
import fcntl
import json
import os
import shutil
import sys
import time
from copy import copy
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".config"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics.utils  # noqa: E402

ultralytics.utils.NUM_THREADS = 4  # read by the modules imported next

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.build import InfiniteDataLoader, build_yolo_dataset, seed_worker  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator  # noqa: E402
from ultralytics.utils import nms, ops  # noqa: E402
from ultralytics.utils.loss import v8DetectionLoss  # noqa: E402
from ultralytics.utils.tal import make_anchors  # noqa: E402
from ultralytics.utils.torch_utils import unwrap_model  # noqa: E402

sys.path.insert(0, str(HERE))
import score  # noqa: E402

EPOCH = 928


class EvenMix(torch.utils.data.Sampler):
    """EPOCH images a time, half of them synthetic if the arm has any, going through every image before repeating one."""

    def __init__(self, files, seed):
        synthetic = np.array([Path(f).name.startswith("synth_") for f in files])
        self.pools = [pool for pool in (np.flatnonzero(~synthetic), np.flatnonzero(synthetic)) if len(pool)]
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return EPOCH

    def __iter__(self):
        epoch, share = self.epoch, EPOCH // len(self.pools)
        self.epoch += 1
        picked = []
        for k, pool in enumerate(self.pools):
            turns = range(epoch * share // len(pool), ((epoch + 1) * share - 1) // len(pool) + 1)
            order = np.concatenate([np.random.default_rng((self.seed, k, t)).permutation(pool) for t in turns])
            start = epoch * share - turns[0] * len(pool)
            picked.append(order[start : start + share])
        yield from np.random.default_rng((self.seed, 9, epoch)).permutation(np.concatenate(picked)).tolist()


def add_regions(labels, regions, nc):
    """Each region becomes a label of class nc + its class, so that augmentation moves it with the image."""
    for label in labels:
        boxes = np.array(regions.get(Path(label["im_file"]).name, []), np.float32).reshape(-1, 5)
        if not len(boxes):
            continue
        h, w = label["shape"]
        corners = boxes[:, 1:] / np.array([w, h, w, h], np.float32)
        centres, sizes = (corners[:, :2] + corners[:, 2:]) / 2, corners[:, 2:] - corners[:, :2]
        label["cls"] = np.concatenate([label["cls"], boxes[:, :1] + nc]).astype(np.float32)
        label["bboxes"] = np.concatenate([label["bboxes"], np.hstack([centres, sizes])]).astype(np.float32)


class MaskedLoss(v8DetectionLoss):
    """Labels of class nc and above are ignore.json regions, not objects."""

    def loss(self, preds, batch):
        region = batch["cls"].view(-1) >= self.nc
        if not region.any():
            return super().loss(preds, batch)
        hidden = self.hidden(preds, *(batch[k][region] for k in ("batch_idx", "cls", "bboxes")))
        objects = {**batch, **{k: batch[k][~region] for k in ("batch_idx", "cls", "bboxes")}}
        bce = self.bce
        self.bce = lambda scores, targets: bce(scores, targets).masked_fill(hidden & (targets == 0), 0)
        try:
            return super().loss(preds, objects)
        finally:
            self.bce = bce

    def hidden(self, preds, batch_idx, cls, bboxes):
        """(images, anchors, classes): anchors whose centre is in a region of that class or whose box is mostly inside one."""
        feats = preds["feats"]
        anchors, strides = make_anchors(feats, self.stride, 0.5)
        size = torch.tensor(feats[0].shape[2:], device=anchors.device, dtype=anchors.dtype) * self.stride[0]
        boxes = self.bbox_decode(anchors, preds["boxes"].permute(0, 2, 1).detach()) * strides
        regions = ops.xywh2xyxy(bboxes * size[[1, 0, 1, 0]])[:, None]
        centres = (anchors * strides)[None]
        inside = ((centres >= regions[..., :2]) & (centres <= regions[..., 2:])).all(2)
        own = boxes[batch_idx.long()]
        inter = (torch.minimum(own[..., 2:], regions[..., 2:]) - torch.maximum(own[..., :2], regions[..., :2])).clamp(min=0).prod(2)
        covered = inter > 0.5 * (own[..., 2:] - own[..., :2]).prod(2).clamp(min=1e-9)
        images, count = feats[0].shape[0], anchors.shape[0]
        rows = batch_idx.long() * self.nc + cls.view(-1).long() - self.nc
        hit = torch.nn.functional.one_hot(rows, images * self.nc).T.float() @ (inside | covered).float()
        return hit.view(images, self.nc, count).permute(0, 2, 1) > 0


def image_rows(found, pbatch):
    """Rows of class, score and corners in pixels of the image file, the frame score.load_truth uses."""
    boxes = ops.scale_boxes(pbatch["imgsz"], found[:, :4].clone(), pbatch["ori_shape"], ratio_pad=pbatch["ratio_pad"])
    return [
        [int(c), round(float(s), 5), *(round(float(v), 2) for v in xyxy)]
        for c, s, xyxy in zip(found[:, 5].cpu(), found[:, 4].cpu(), boxes.cpu(), strict=True)
    ]


class MaskedValidator(DetectionValidator):
    """Ultralytics' validation, with the numbers that count from score.py; Ultralytics' own are kept under stock/.

    score.py gets single-label suppression, as predict.py and the robot have, not the multi-label kind Ultralytics validates.
    """

    truth = None

    def init_metrics(self, model):
        super().init_metrics(model)
        self.found = {}

    def postprocess(self, preds):
        self.single = nms.non_max_suppression(preds, self.args.conf, self.args.iou, max_det=self.args.max_det)
        return super().postprocess(preds)

    def update_metrics(self, preds, batch):
        super().update_metrics(preds, batch)
        for found, pbatch in zip(self.single, self._prepare_batch(batch), strict=True):
            self.found[Path(pbatch["im_file"]).name] = image_rows(found, pbatch)

    def get_stats(self):
        stock = {k.replace("metrics/", "stock/"): v for k, v in super().get_stats().items() if k.startswith("metrics/")}
        if self.truth is None:
            images = Path(self.data["val"])
            self.truth = score.load_truth(images.parent.parent, images.parent.parent / "ignore.json", images.name)
        found = score.suppress({name: self.found.get(name, []) for name in self.truth})
        ap = score.evaluate(found, self.truth)
        table = score.counts(found, self.truth, 0.25).sum(0)
        precision, recall, _ = score.rates(table)
        return {
            "metrics/precision(B)": float(precision), "metrics/recall(B)": float(recall),
            "metrics/mAP50(B)": float(np.nanmean(ap[:, 0])), "metrics/mAP50-95(B)": float(np.nanmean(ap)),
            **stock, "fitness": float(np.nanmean(ap)),
        }


class Trainer(DetectionTrainer):
    unmasked = False

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        dataset = build_yolo_dataset(self.args, img_path, batch, self.data, mode=mode, rect=False, stride=stride)
        if mode == "train" and not self.unmasked:
            regions = json.loads((Path(self.args.data).parent / "ignore.json").read_text())
            add_regions(dataset.labels, regions, self.data["nc"])
        return dataset

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return MaskedValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args), _callbacks=self.callbacks)

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode="train"):
        loader = super().get_dataloader(dataset_path, batch_size, rank, mode)
        if mode != "train":
            return loader
        return InfiniteDataLoader(
            dataset=loader.dataset, batch_size=batch_size, sampler=EvenMix(loader.dataset.im_files, self.args.seed),
            num_workers=self.args.workers, collate_fn=loader.collate_fn, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(self.args.seed),
        )


def continue_sampling(trainer):
    trainer.train_loader.sampler.epoch = trainer.start_epoch


def mask_loss(trainer):
    model = unwrap_model(trainer.model)
    model.criterion = MaskedLoss(model)


def flushed_copies(paths, folder):
    """Copies in folder/copies, the previous ones in folder/copies.older: safe against shutdowns."""
    part, copies, older = (folder / name for name in ("copies.part", "copies", "copies.older"))
    part.mkdir(parents=True, exist_ok=True)
    for path in paths:
        shutil.copyfile(path, part / path.name)
        with (part / path.name).open("rb+") as f:
            fcntl.fcntl(f, fcntl.F_FULLFSYNC)  # os.fsync leaves the data in the drive's own cache on macOS
    shutil.rmtree(older, ignore_errors=True)
    if copies.exists():
        copies.rename(older)
    part.rename(copies)


def keep_copies(mirror):
    """After each epoch, both checkpoints are copied beside themselves and to mirror, if given."""

    def save(trainer):
        if mirror:
            flushed_copies((trainer.last, trainer.best), mirror)
        flushed_copies((trainer.last, trainer.best), trainer.wdir)

    return save


def epoch_of(path):
    """Last finished epoch of a checkpoint, -1 if training is complete, None if the file is missing or damaged."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)["epoch"]
    except Exception:  # torch raises many types for a truncated file
        return None


def last_epoch(weights, mirror=None):
    """Epoch to continue from, after putting the newest good pair of checkpoints in weights."""
    names = ("last.pt", "best.pt")
    folders = [weights, weights / "copies", weights / "copies.older"]
    if mirror:
        folders += [mirror / "copies", mirror / "copies.older"]
    found = []
    for folder in folders:
        epochs = [epoch_of(folder / name) for name in names]
        if None not in epochs:
            newest = float("inf") if epochs[0] < 0 else epochs[0]
            found.append((newest, -len(found), folder, epochs[0]))
    if not found:
        return None
    *_, folder, epoch = max(found)
    if folder != weights:
        weights.mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copyfile(folder / name, weights / name)
    return epoch


def check_masking(out, unmasked, resuming):
    """A run keeps the masking it started with. Runs from before masking have no record and trained unmasked."""
    record, wanted = out / "masking", "unmasked" if unmasked else "masked"
    if resuming:
        stored = record.read_text().strip() if record.exists() else "unmasked"
        if stored != wanted:
            raise SystemExit(f"{out.name} trained {stored} so far; continue it {'with' if stored == 'unmasked' else 'without'} --unmasked")
    out.mkdir(parents=True, exist_ok=True)
    record.write_text(wanted + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--weights", default="yolo11n.pt")
    p.add_argument("--data", type=Path, default=HERE.parent / "data/train640_r2")
    p.add_argument("--tag", default="")
    p.add_argument("--set", nargs="*", default=[], help="extra Ultralytics arguments, key=number")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--rest", type=float, default=0, help="seconds of sleep after each batch")
    p.add_argument("--mirror", type=Path, help="another disk's folder for checkpoint copies")
    p.add_argument("--unmasked", action="store_true", help="train on ignore.json regions as background")
    args = p.parse_args()

    name = f"{args.arm}{args.tag}_s{args.seed}"
    out = args.project.resolve() / name
    if (out / "done").exists():
        return print(f"{name} already done")
    last = out / "weights/last.pt"
    epoch = last_epoch(last.parent, args.mirror)
    if epoch is None or epoch >= 0:
        check_masking(out, args.unmasked, resuming=epoch is not None)
    if epoch is not None and epoch >= 0:
        model, settings = YOLO(last), dict(resume=True)
    elif epoch is not None:
        return (out / "done").write_text("")
    else:
        model = YOLO(HERE / args.weights)
        settings = dict(
            data=str(args.data / f"{args.arm}_s{args.seed}.yaml"), epochs=args.epochs, seed=args.seed,
            project=str(out.parent), name=name, exist_ok=True, imgsz=640, batch=16, optimizer="AdamW", lr0=0.0017,
            momentum=0.9, cos_lr=True, close_mosaic=3, warmup_epochs=1, amp=False, patience=0, plots=False,
        )
        settings |= {key: float(value) if "." in value else int(value) for key, value in (s.split("=") for s in args.set)}
    model.add_callback("on_train_start", continue_sampling)
    model.add_callback("on_train_start", mask_loss)
    model.add_callback("on_model_save", keep_copies(args.mirror))
    if args.rest:
        model.add_callback("on_train_batch_end", lambda trainer: time.sleep(args.rest))
    start = time.time()
    Trainer.unmasked = args.unmasked
    model.train(trainer=Trainer, device="mps", workers=args.workers, **settings)
    for name in ("copies", "copies.older"):
        shutil.rmtree(out / "weights" / name, ignore_errors=True)
    if args.mirror:
        shutil.rmtree(args.mirror, ignore_errors=True)
    (out / "done").write_text(f"{time.time() - start:.0f}\n")


if __name__ == "__main__":
    main()
