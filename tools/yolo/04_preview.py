#!/usr/bin/env python3
"""
04_preview.py : 라벨을 사진 위에 그려서 한 장에 여러 장씩 모아 보기 (빠른 검수용)

출력:
  ~/cube_dataset/work/preview/A_000.jpg, A_001.jpg, ...  (사진 24장씩 한 판)

초록 박스 + 글자 + 첫 꼭짓점(빨간 점)을 그림.
박스가 큐브 윗면에서 벗어났거나 글자가 틀린 사진은 파일 이름을 적어 두고
X-AnyLabeling에서 고치거나, 사진과 txt를 함께 지우면 됨.

사용법:
  python 04_preview.py              # 전체
  python 04_preview.py --only A     # A만
  python 04_preview.py --only box   # 상자 사진만
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
TILE, COLS, ROWS = 320, 6, 4


def draw(img_path, lbl_path):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    if os.path.exists(lbl_path):
        for l in open(lbl_path):
            p = l.split()
            if len(p) != 9:
                continue
            pts = (np.array(p[1:], float).reshape(4, 2) * [w, h]).astype(int)
            cv2.polylines(img, [pts], True, (0, 220, 0), max(2, w // 300))
            cv2.circle(img, tuple(pts[0]), max(4, w // 150), (0, 0, 255), -1)
            cv2.putText(img, CLASSES[int(p[0])], tuple(pts.min(0) + [0, -8]),
                        cv2.FONT_HERSHEY_SIMPLEX, w / 600, (0, 0, 255), max(2, w // 300))
    else:
        cv2.putText(img, "NO LABEL", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
    s = TILE / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    tile = np.full((TILE, TILE, 3), 40, np.uint8)
    tile[:img.shape[0], :img.shape[1]] = img
    name = os.path.basename(img_path)[:40]
    cv2.putText(tile, name, (4, TILE - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--only", default=None, help="A, 1, box 등 한 그룹만")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    out = os.path.join(root, "work", "preview")
    os.makedirs(out, exist_ok=True)

    groups = defaultdict(list)
    for f in sorted(os.listdir(img_dir)):
        g = f.split("__")[0]
        if a.only is None or g == a.only:
            groups[g].append(f)

    per = COLS * ROWS
    for g, files in groups.items():
        for k in range(0, len(files), per):
            tiles = [draw(os.path.join(img_dir, f),
                          os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt"))
                     for f in files[k:k + per]]
            tiles += [np.zeros((TILE, TILE, 3), np.uint8)] * (per - len(tiles))
            rows = [np.hstack(tiles[r * COLS:(r + 1) * COLS]) for r in range(ROWS)]
            cv2.imwrite(os.path.join(out, f"{g}_{k // per:03d}.jpg"), np.vstack(rows))
        print(f"[{g:>3}] {len(files)}장 → {out}/{g}_*.jpg")


if __name__ == "__main__":
    main()
