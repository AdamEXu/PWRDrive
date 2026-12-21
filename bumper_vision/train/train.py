"""Train one arm for a fixed number of steps on MPS. Run inside train/.venv. Continues an interrupted run.

    .venv/bin/python train.py real --seed 0 --epochs 32 --project ../runs/train2/main
"""

import argparse
import fcntl
import os
import shutil
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(HERE / ".config"))
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import ultralytics.utils  # noqa: E402

ultralytics.utils.NUM_THREADS = 4  # read by the modules imported next

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.build import InfiniteDataLoader, seed_worker  # noqa: E402
from ultralytics.models.yolo.detect import DetectionTrainer  # noqa: E402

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


class Trainer(DetectionTrainer):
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
    args = p.parse_args()

    name = f"{args.arm}{args.tag}_s{args.seed}"
    out = args.project.resolve() / name
    if (out / "done").exists():
        return print(f"{name} already done")
    last = out / "weights/last.pt"
    epoch = last_epoch(last.parent, args.mirror)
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
    model.add_callback("on_model_save", keep_copies(args.mirror))
    if args.rest:
        model.add_callback("on_train_batch_end", lambda trainer: time.sleep(args.rest))
    start = time.time()
    model.train(trainer=Trainer, device="mps", workers=args.workers, **settings)
    for name in ("copies", "copies.older"):
        shutil.rmtree(out / "weights" / name, ignore_errors=True)
    if args.mirror:
        shutil.rmtree(args.mirror, ignore_errors=True)
    (out / "done").write_text(f"{time.time() - start:.0f}\n")


if __name__ == "__main__":
    main()
