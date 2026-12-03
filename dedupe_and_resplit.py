"""
Remove train/test overlap and rebuild a clean train/test split (80/20 by default).

Input layout (what flatten_dataset.py produced):
    Fruits_flat/train/<Class>/*.jpg
    Fruits_flat/test/<Class>/*.jpg

What it does:
  1. Prints a report: how many test images are exact copies of train images
     (and how many duplicates exist inside each split).
  2. Pools every image, keeps ONE copy of each exact duplicate.
  3. Optional --near: also groups near-duplicates (resized / re-saved /
     slightly edited copies) using a perceptual hash. Near-duplicates are
     kept, but always land in the SAME split, so they can't leak.
  4. Re-splits each class into train/test (default 80/20). Set --val above 0
     (e.g. --train 0.70 --val 0.15) if you also want a validation folder.
  5. Copies the result into a NEW folder. Your originals are never touched.

Usage:
    python dedupe_and_resplit.py --src D:\\Downloads\\Fruits_flat --dst D:\\Downloads\\Fruits_clean
    python dedupe_and_resplit.py --src ... --dst ... --near      (needs: pip install imagehash)
    python dedupe_and_resplit.py --src ... --dst ... --report-only
"""
import argparse
import hashlib
import random
import shutil
from collections import defaultdict
from pathlib import Path

EXTS = {".jpg", ".jpeg"}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def collect(src):
    """Return list of dicts: path, origin (train/test), cls, md5."""
    items = []
    for origin in ("train", "test"):
        base = src / origin
        if not base.is_dir():
            print(f"WARNING: {base} not found")
            continue
        for cls_dir in sorted(d for d in base.iterdir() if d.is_dir()):
            files = [f for f in sorted(cls_dir.iterdir()) if f.suffix.lower() in EXTS]
            for f in files:
                items.append({"path": f, "origin": origin, "cls": cls_dir.name, "md5": md5(f)})
            print(f"hashed {origin}/{cls_dir.name}: {len(files)} files")
    return items


def report(items):
    by_hash = defaultdict(list)
    for it in items:
        by_hash[it["md5"]].append(it)

    n_train = sum(1 for i in items if i["origin"] == "train")
    n_test = sum(1 for i in items if i["origin"] == "test")
    train_hashes = {i["md5"] for i in items if i["origin"] == "train"}
    test_leaked = sum(1 for i in items if i["origin"] == "test" and i["md5"] in train_hashes)
    dup_in = {o: sum(1 for i in items if i["origin"] == o) -
                 len({i["md5"] for i in items if i["origin"] == o}) for o in ("train", "test")}
    conflicts = [h for h, v in by_hash.items() if len({i["cls"] for i in v}) > 1]

    print("\n=== OVERLAP REPORT ===")
    print(f"train images: {n_train} | test images: {n_test}")
    if n_test:
        print(f"test images that are exact copies of a train image: "
              f"{test_leaked} ({100 * test_leaked / n_test:.1f}%)")
    print(f"duplicates inside train: {dup_in['train']} | inside test: {dup_in['test']}")
    print(f"same image filed under different classes (label conflicts): {len(conflicts)}")
    print(f"unique images overall: {len(by_hash)}\n")
    return set(conflicts)


def near_groups(cls_items, uf, threshold):
    """Union items in one class whose perceptual hashes are within `threshold` bits."""
    import numpy as np
    from PIL import Image
    try:
        import imagehash
    except ImportError:
        raise SystemExit("--near needs the imagehash package: pip install imagehash")

    hashes = np.array([int(str(imagehash.phash(Image.open(it["path"]).convert("RGB"))), 16)
                       for it in cls_items], dtype=np.uint64)
    for i in range(len(hashes) - 1):
        x = hashes[i + 1:] ^ hashes[i]
        dist = np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(axis=1)
        for j in np.nonzero(dist <= threshold)[0]:
            uf.union(i, i + 1 + int(j))


def split_groups(groups, fractions, rng):
    """Assign whole groups to train/val/test per class, close to the target fractions."""
    total = sum(len(g) for g in groups)
    targets = [total * fractions[0], total * (fractions[0] + fractions[1])]
    rng.shuffle(groups)
    out = {"train": [], "val": [], "test": []}
    seen = 0
    for g in groups:
        name = "train" if seen < targets[0] else "val" if seen < targets[1] else "test"
        out[name].extend(g)
        seen += len(g)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--dst", required=True, type=Path)
    p.add_argument("--train", type=float, default=0.80)
    p.add_argument("--val", type=float, default=0.0)  # test = remainder
    p.add_argument("--near", action="store_true", help="also group near-duplicates")
    p.add_argument("--near-threshold", type=int, default=4,
                   help="max perceptual-hash bit difference counted as near-duplicate")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    items = collect(args.src)
    conflicts = report(items)
    if args.report_only:
        return

    rng = random.Random(args.seed)
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["cls"]].append(it)

    totals = {"train": 0, "val": 0, "test": 0}
    for cls, cls_all in sorted(by_cls.items()):
        # keep one copy per exact duplicate; drop images with conflicting labels
        unique = {}
        for it in cls_all:
            if it["md5"] not in conflicts:
                unique.setdefault(it["md5"], it)
        cls_items = list(unique.values())

        uf = UnionFind(len(cls_items))
        if args.near:
            near_groups(cls_items, uf, args.near_threshold)
        groups = defaultdict(list)
        for i, it in enumerate(cls_items):
            groups[uf.find(i)].append(it)

        splits = split_groups(list(groups.values()), (args.train, args.val), rng)
        for name, members in splits.items():
            if not members:  # e.g. no validation split requested
                continue
            out = args.dst / name / cls
            out.mkdir(parents=True, exist_ok=True)
            for it in members:
                target = out / it["path"].name
                if target.exists():  # same filename, different image
                    target = out / f"{it['md5'][:8]}_{it['path'].name}"
                shutil.copy2(it["path"], target)
            totals[name] += len(members)
        print(f"{cls}: {len(cls_all)} -> {len(cls_items)} unique | "
              f"train {len(splits['train'])} / val {len(splits['val'])} / test {len(splits['test'])}")

    print("\nTotals:", totals)
    print(f"Clean dataset written to: {args.dst}")


if __name__ == "__main__":
    main()