"""Write and read the image lists that export_rubik.py calibrates INT8 on, with a SHA-256 of each image.

    uv run --no-project python train/calibration.py data/train640_r3 r2all_s0.txt --real 100 --synthetic 100 --out train/calibration/r2all_s0_200.txt

The list is a training list of the dataset (an arm such as r2all_s0.txt, or images/train for the whole folder).
Real and synthetic images are each spread evenly over that list in sorted order. Paths are relative to the dataset.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pick(root, source, real, synthetic):
    if (root / source).is_dir():
        files = sorted(path.relative_to(root).as_posix() for path in (root / source).glob("*.jpg"))
    else:
        files = sorted(line.removeprefix("./") for line in (root / source).read_text().split())
    picked = []
    for count, pool in ((real, [f for f in files if not Path(f).name.startswith("synth_")]), (synthetic, [f for f in files if Path(f).name.startswith("synth_")])):
        if count > len(pool):
            raise SystemExit(f"{count} asked, {len(pool)} in {source}")
        picked += [pool[i] for i in np.linspace(0, len(pool) - 1, count).astype(int)] if count else []
    return picked


def read(manifest, root):
    """Image paths of a manifest, after checking every hash."""
    paths = []
    for line in Path(manifest).read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split()
        if digest(root / name) != expected:
            raise SystemExit(f"{name} differs from {manifest}")
        paths.append(root / name)
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("source", help="list file or folder inside root")
    p.add_argument("--real", type=int, required=True)
    p.add_argument("--synthetic", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    picked = pick(args.root, args.source, args.real, args.synthetic)
    header = f"# {args.source} in {args.root.name}: {args.real} real, {args.synthetic} synthetic, spread evenly\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(header + "".join(f"{name} {digest(args.root / name)}\n" for name in picked))
    print(f"{len(picked)} images in {args.out}")


if __name__ == "__main__":
    main()
