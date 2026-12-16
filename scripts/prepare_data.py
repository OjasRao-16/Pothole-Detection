import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
from PIL import Image

RAW = Path("data/raw")
OUT = Path("data/processed")
SPLITS = ["train", "valid", "test"]
SEED = 42
RATIOS = (0.70, 0.20, 0.10)
CLASS_NAMES = ["pothole", "crack"]  # index 0 = pothole, index 1 = crack
ORIGINAL_CLASS = {"potholes": 0, "crack": 1}


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def original_key(path):
    # "00010_jpg.rf.818b...jpg" -> "00010_jpg"; plain names stay as they are
    return re.split(r"\.rf\.", path.stem)[0]


def collect_images():
    items = []
    for src in ORIGINAL_CLASS:
        for split in SPLITS:
            folder = RAW / src / split / "images"
            for img in sorted(folder.iterdir()):
                if img.is_file():
                    label = RAW / src / split / "labels" / (img.stem + ".txt")
                    items.append({"src": src, "img": img, "label": label})
    return items


def build_groups(items):
    uf = UnionFind(len(items))

    # Link items that share an original image name (crack augmentation copies)
    by_key = defaultdict(list)
    for i, it in enumerate(items):
        by_key[(it["src"], original_key(it["img"]))].append(i)
    for idxs in by_key.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    # Link items with the same perceptual hash (cross-dataset duplicates)
    by_hash = defaultdict(list)
    for i, it in enumerate(items):
        with Image.open(it["img"]) as im:
            by_hash[imagehash.phash(im)].append(i)
    for idxs in by_hash.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)

    groups = defaultdict(list)
    for i in range(len(items)):
        groups[uf.find(i)].append(i)
    return list(groups.values())


def split_groups(groups):
    rng = random.Random(SEED)
    rng.shuffle(groups)
    n = len(groups)
    n_train = round(n * RATIOS[0])
    n_valid = round(n * RATIOS[1])
    return {
        "train": groups[:n_train],
        "valid": groups[n_train:n_train + n_valid],
        "test": groups[n_train + n_valid:],
    }


def remap_label(src_path, dst_path, target_class):
    """Rewrite all polygon/box class IDs in a YOLO label file to target_class."""
    remapped_lines = []
    for raw_line in src_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if not parts:
            continue
        parts[0] = str(target_class)
        remapped_lines.append(" ".join(parts))
    content = "\n".join(remapped_lines) + ("\n" if remapped_lines else "")
    dst_path.write_text(content, encoding="utf-8")
    return len(remapped_lines)


def _clear_files(folder):
    if folder.exists():
        for p in folder.iterdir():
            if p.is_file():
                p.unlink()


def copy_split(items, splits):
    stats = {}
    for split_name, groups in splits.items():
        split_dir = OUT / split_name
        img_dir = split_dir / "images"
        lbl_dir = split_dir / "labels"
        _clear_files(img_dir)
        _clear_files(lbl_dir)
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        class_counts = Counter()
        image_count = 0
        for group in groups:
            for i in group:
                it = items[i]
                target_cls = ORIGINAL_CLASS[it["src"]]
                # Prefix with source so filenames never collide between datasets
                new_stem = f"{it['src']}_{it['img'].stem}"
                shutil.copy2(it["img"], img_dir / (new_stem + it["img"].suffix))
                image_count += 1
                if it["label"].exists():
                    n_instances = remap_label(
                        it["label"], lbl_dir / (new_stem + ".txt"), target_cls
                    )
                    class_counts[CLASS_NAMES[target_cls]] += n_instances
                else:
                    print(f"WARNING: no label for {it['img']}")

        stats[split_name] = {
            "images": image_count,
            "groups": len(groups),
            "instances": dict(class_counts),
        }
    return stats


def write_yaml():
    # Repo-relative root; scripts/train.py also resolves absolute paths at runtime for Colab/Kaggle
    text = (
        f"path: {OUT.as_posix()}\n"
        "train: train/images\n"
        "val: valid/images\n"
        "test: test/images\n\n"
        f"nc: {len(CLASS_NAMES)}\n"
        f"names: {CLASS_NAMES}\n"
    )
    (OUT / "data.yaml").write_text(text, encoding="utf-8")


def main():
    items = collect_images()
    print(f"Total images found: {len(items)}")

    groups = build_groups(items)
    print(f"Groups after merging copies and duplicates: {len(groups)}")

    splits = split_groups(groups)
    stats = copy_split(items, splits)
    write_yaml()
    (OUT / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    for name, info in stats.items():
        print(
            f"{name}: {info['images']} images in {info['groups']} groups | instances: {info['instances']}"
        )
    print(f"Wrote processed dataset to {OUT}")


if __name__ == "__main__":
    main()