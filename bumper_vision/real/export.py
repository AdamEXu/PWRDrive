"""Write labels.json as a YOLO dataset, split by match, with a contact sheet of every frame."""

import collections
import json
import shutil

import cv2
from common import CLASSES, CLIPS, DATA, HERE, load
from sheet import draw, write_sheets

OUT = DATA / "yolo"
SHEETS = DATA / "sheets"
VAL_MATCHES = {"GX010206", "GX010221", "GX010288"}


def split_of(event: str, clip: str) -> str:
    if event == "berkeley":
        return "test"
    match = CLIPS[event][clip].get("match", clip)
    return "val" if match in VAL_MATCHES else "train"


def yolo_line(cls: str, box: list[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box
    values = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height, (x2 - x1) / width, (y2 - y1) / height
    return f"{'RB'.index(cls)} " + " ".join(f"{v:.6f}" for v in values)


def main():
    labels = json.loads((DATA / "labels.json").read_text())
    ignore = json.loads((DATA / "ignore.json").read_text())
    unsure = json.loads((DATA / "unsure.json").read_text())
    review = (HERE / "berkeley_to_review.txt").read_text().split()
    for folder in (OUT, SHEETS):
        if folder.exists():
            shutil.rmtree(folder)

    counts = collections.defaultdict(collections.Counter)
    tiles = collections.defaultdict(list)
    ignored = {}
    for frame, boxes in sorted(labels.items()):
        event, clip, name = frame.split("/")
        split = split_of(event, clip)
        stem = f"{event}_{clip}_{name.removesuffix('.jpg')}"
        image = load(frame)
        height, width = image.shape[:2]
        for kind in ("images", "labels"):
            (OUT / kind / split).mkdir(parents=True, exist_ok=True)
        path = OUT / "images" / split / f"{stem}.jpg"
        cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 93])
        lines = [yolo_line(cls, box, width, height) for cls, *box in boxes]
        (OUT / "labels" / split / f"{stem}.txt").write_text("".join(f"{x}\n" for x in lines))
        if frame in ignore:
            ignored[f"{stem}.jpg"] = [["RB".index(cls), *box] for cls, *box in ignore[frame]]

        for key in ((split, event, clip), (split, event, "all")):
            counts[key].update(b[0] for b in boxes)
            counts[key].update(["frames"] + (["empty"] if not boxes else []))
        tiles[f"{split}_{event}_{clip}"].append(draw(frame, boxes, 640, False, False))

    names = "".join(f"  {i}: {name}\n" for i, name in enumerate(CLASSES))
    (OUT / "data.yaml").write_text(
        f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{names}"
    )
    (OUT / "ignore.json").write_text(json.dumps(ignored, indent=0))
    for name, images in tiles.items():
        write_sheets(images, 3, 4, SHEETS / name)
    for frame in review:
        tile = draw(frame, labels[frame], 1280, False, True)
        for n, (_, *box) in enumerate(ignore.get(frame, [])):
            corners = [round(v * 1280 / 1920) for v in box]
            cv2.rectangle(tile, corners[:2], corners[2:], (0, 255, 255), 1)
            cv2.putText(tile, f"?{n}", (corners[0], corners[1] - 4), 0, 0.5, (0, 255, 255), 1)
        cv2.rectangle(tile, (0, 40), (1280, 64), (0, 0, 0), -1)
        cv2.putText(tile, unsure[frame], (22, 58), 0, 0.55, (255, 255, 255), 1)
        tiles["review"].append(tile)
    write_sheets(tiles["review"], 1, 3, SHEETS / "review_first_berkeley")

    lines = ["| split | event | clip | frames | without bumpers | red | blue |", "|" + "---|" * 7]
    for (split, event, clip), c in sorted(counts.items()):
        cells = (split, event, clip, c["frames"], c["empty"], c["R"], c["B"])
        lines.append("| " + " | ".join(map(str, cells)) + " |")
    table = "\n".join(lines) + "\n"
    (HERE / "COUNTS.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
