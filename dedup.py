#!/usr/bin/env python3

import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict
import sys

METHOD = cv2.TM_CCOEFF_NORMED
THRESHOLD = 0.90
DRY_RUN = False   # set to False to actually delete
DELETE = True   # if False, moves to ./deduped/

def load_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Cannot read {path}")
    return img


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        a = cv2.resize(a, (b.shape[1], b.shape[0]))
    res = cv2.matchTemplate(a, b, METHOD)
    return float(np.max(res))


def main(root: Path):
    files = sorted(root.glob("*.png"))

    groups = defaultdict(list)
    for f in files:
        num = f.stem.split("_")[0]
        groups[num].append(f)

    dedup_dir = root / "deduped"
    if not DRY_RUN and not DELETE:
        dedup_dir.mkdir(exist_ok=True)

    for num, group in groups.items():
        if len(group) < 2:
            continue

        refs = []

        for path in group:
            img = load_gray(path)
            is_dup = False

            for ref_img, ref_path in refs:
                score = similarity(img, ref_img)

                if score >= THRESHOLD:
                    is_dup = True
                    action = "WOULD REMOVE" if DRY_RUN else "REMOVING"
                    print(f"[{action}] {path.name}  ~  {ref_path.name}  score={score:.3f}")

                    if not DRY_RUN:
                        if DELETE:
                            path.unlink()
                        else:
                            path.rename(dedup_dir / path.name)
                    break

            if not is_dup:
                refs.append((img, path))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: dedup_by_template.py <directory>")
        sys.exit(1)

    main(Path(sys.argv[1]))