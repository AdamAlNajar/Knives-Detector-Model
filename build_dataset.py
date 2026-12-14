"""Merge OPIXray (knives) and PIDray (guns) into one 6-class YOLO dataset and zip it for Colab.

Expects the extracted archives in data/raw/{opixray,pidray,clcxray}. Writes data/<name>/ and
data/<name>.zip. Pass --clcxray to also add CLCXray's extra knives.
"""
import argparse
import json
import os
import random
import shutil
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

from PIL import Image

from convert_opixray import CLASSES as KNIFE_CLASSES

CLASSES = KNIFE_CLASSES + ["Gun"]  # new classes go last so the existing ids do not move
RAW = "data/raw"
MAX_SIDE = 960  # training runs at 640, so full-size scans only make the upload bigger

# PIDray's "Knife" does not say which kind, so those images are left out completely.
PIDRAY_MAP = {"Gun": "Gun", "Scissors": "Scissor"}
# Checked by eye: "blade" is a fixed kitchen blade and "knife" is a cleaver. Neither is a utility knife.
CLCXRAY_MAP = {
    "blade": "Straight_Knife",
    "dagger": "Straight_Knife",
    "knife": "Straight_Knife",
    "scissors": "Scissor",
    "SwissArmyKnife": "Multi-tool_Knife",
}
CLCXRAY_NAMES = ["blade", "scissors", "knife", "dagger", "SwissArmyKnife"]  # ids 5+ are containers


def split_blocks(names, val_fraction=0.1, block=25, seed=0):
    """Pick validation names in runs of neighbours, since neighbouring scans can be near-duplicates."""
    names = sorted(names)
    blocks = [names[i:i + block] for i in range(0, len(names), block)]
    random.Random(seed).shuffle(blocks)
    return {n for b in blocks[:max(1, round(len(blocks) * val_fraction))] for n in b}


def load_opixray(split):
    """Return [(image path, [(class, x1, y1, x2, y2)])] in pixels."""
    root = f"{RAW}/opixray/{split}"
    items = []
    for ann in sorted(os.listdir(f"{root}/{split}_annotation")):
        boxes = []
        with open(f"{root}/{split}_annotation/{ann}") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 6:
                    boxes.append((parts[1], *map(float, parts[2:])))
        items.append((f"{root}/{split}_image/{ann[:-4]}.jpg", boxes))
    return items


def load_pidray(split):
    """Return the scans without a generic knife, grouped as gun / scissors / clean."""
    with open(f"{RAW}/pidray/annotations/xray_{split}.json") as f:
        data = json.load(f)
    names = {c["id"]: c["name"] for c in data["categories"]}
    labels = defaultdict(list)
    for a in data["annotations"]:
        labels[a["image_id"]].append((names[a["category_id"]], a["bbox"]))

    groups = defaultdict(list)
    for im in data["images"]:
        path = f"{RAW}/pidray/images/{im['file_name']}"
        found = {name for name, _ in labels[im["id"]]}
        if not found or "Knife" in found or not os.path.exists(path):
            continue
        boxes = [(PIDRAY_MAP[n], x, y, x + w, y + h) for n, (x, y, w, h) in labels[im["id"]] if n in PIDRAY_MAP]
        group = "gun" if "Gun" in found else "scissors" if "Scissors" in found else "clean"
        groups[group].append((path, boxes))
    return groups


def load_clcxray(split):
    root = f"{RAW}/clcxray/CLCXray/{split}"
    items = []
    for ann in sorted(os.listdir(f"{root}/labels")):
        path = f"{root}/Images/{ann[:-4]}.png"
        if not os.path.exists(path):
            continue
        with Image.open(path) as im:
            w, h = im.size
        boxes = []
        with open(f"{root}/labels/{ann}") as f:
            for line in f:
                c, cx, cy, bw, bh = map(float, line.split())
                if int(c) < len(CLCXRAY_NAMES):
                    boxes.append((CLCXRAY_MAP[CLCXRAY_NAMES[int(c)]],
                                  (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        items.append((path, boxes))
    return items


def write_item(job):
    """Save one scan as JPEG plus its YOLO label. Every source gets the same treatment."""
    (src, boxes), out, split, prefix = job
    stem = f"{prefix}_{os.path.splitext(os.path.basename(src))[0]}"
    lines, used = [], []
    with Image.open(src) as im:
        im = im.convert("RGB")
        w, h = im.size
        for name, x1, y1, x2, y2 in boxes:
            x1, x2 = sorted((min(max(x1, 0), w), min(max(x2, 0), w)))
            y1, y2 = sorted((min(max(y1, 0), h), min(max(y2, 0), h)))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            box = ((x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h)
            lines.append(f"{CLASSES.index(name)} " + " ".join(f"{v:.6f}" for v in box))
            used.append(name)
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(f"{out}/images/{split}/{stem}.jpg", quality=92)
    with open(f"{out}/labels/{split}/{stem}.txt", "w") as f:
        f.write("\n".join(lines))  # an empty file marks a clean bag
    return split, used


def write_yaml(path, val):
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    with open(path, "w") as f:
        # No "path" key: Ultralytics then uses this file's folder, so it works anywhere.
        f.write(f"train: images/train\nval: images/{val}\nnames:\n{names}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clcxray", type=int, default=0, metavar="N", help="also add N CLCXray scans")
    ap.add_argument("--scissors", type=int, default=600, help="PIDray scissors scans to train on")
    ap.add_argument("--clean", type=int, default=900, help="PIDray scans without guns or blades to train on")
    args = ap.parse_args()
    rng = random.Random(0)

    splits = defaultdict(list)  # split -> [(item, prefix)]

    def add_with_val(items, prefix):
        val = split_blocks([p for p, _ in items])
        for item in items:
            splits["val" if item[0] in val else "train"].append((item, prefix))

    by_class = defaultdict(list)  # split per class so every knife type is in validation
    for item in load_opixray("train"):
        by_class[item[1][0][0]].append(item)
    for items in by_class.values():
        add_with_val(items, "opix")
    splits["test_knives"] = [(i, "opix") for i in load_opixray("test")]

    pid = load_pidray("train")
    add_with_val(pid["gun"] + rng.sample(pid["scissors"], args.scissors) + rng.sample(pid["clean"], args.clean), "pid")
    for s in ("test_easy", "test_hard", "test_hidden"):
        g = load_pidray(s)
        picked = g["gun"] + rng.sample(g["scissors"], 150) + rng.sample(g["clean"], 250)
        splits["test_guns"] += [(i, "pid") for i in picked]

    name = "xray_guns"
    if args.clcxray:
        name += "_clc"
        items = load_clcxray("train")
        add_with_val(rng.sample(items, min(args.clcxray, len(items))), "clc")

    out = f"data/{name}"
    shutil.rmtree(out, ignore_errors=True)
    for s in splits:
        os.makedirs(f"{out}/images/{s}")
        os.makedirs(f"{out}/labels/{s}")
    jobs = [(item, out, s, prefix) for s, items in splits.items() for item, prefix in items]
    counts = defaultdict(Counter)
    with ProcessPoolExecutor() as pool:
        for split, used in pool.map(write_item, jobs, chunksize=32):
            counts[split]["images"] += 1
            counts[split]["clean bags"] += not used
            counts[split].update(used)
    for split, c in counts.items():
        print(split, dict(c))

    write_yaml(f"{out}/xray.yaml", "val")
    write_yaml(f"{out}/test_knives.yaml", "test_knives")
    write_yaml(f"{out}/test_guns.yaml", "test_guns")

    # One upload holds everything Colab needs.
    shutil.copy("models/best.pt", f"{out}/start.pt")
    shutil.copy("train.py", f"{out}/train.py")
    with zipfile.ZipFile(f"{out}.zip", "w", zipfile.ZIP_STORED) as z:
        for folder, _, files in os.walk(out):
            for fn in files:
                if not fn.endswith(".cache"):
                    p = os.path.join(folder, fn)
                    z.write(p, os.path.relpath(p, "data"))
    print(f"Wrote {out}.zip ({os.path.getsize(out + '.zip') / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
