#!/usr/bin/env python3
"""
07_check_labels.py : 라벨 박스를 숫자로 검사해서 "이상해 보이는 것"만 골라 미리보기 만들기

큐브 윗면은 정사각형이라 정상 박스는:
  - 가로·세로 비율이 1에 가까움        → 비율이 --max-ratio 보다 크면 의심 (옆면·두 면 걸침)
  - 같은 글자 안에서 크기가 비슷한 범위 → 그 글자 중앙값의 --min-area ~ --max-area 배를 벗어나면 의심
  - 낱개 사진은 박스가 1개             → 0개 또는 2개 이상이면 의심
  - 클래스 번호가 파일 이름 글자와 같음 → 다르면 의심

출력:
  화면: 글자별 의심 개수 + 파일 목록
  ~/cube_dataset/work/preview/CHECK_00.jpg ...  (의심 사진만, 이유를 사진 위에 표시)

사용법:
  python 07_check_labels.py
  python 07_check_labels.py --max-ratio 1.2      # 더 엄격하게
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
CLS_ID = {c: i for i, c in enumerate(CLASSES)}
TILE_W, TILE_H, COLS, ROWS = 320, 360, 6, 4


def read_boxes(lbl_path, w, h):
    boxes = []
    for l in open(lbl_path):
        p = l.split()
        if len(p) == 9:
            pts = np.array(p[1:], float).reshape(4, 2) * [w, h]
            boxes.append((int(p[0]), pts))
    return boxes


def box_shape(pts):
    s1 = np.linalg.norm(pts[1] - pts[0])
    s2 = np.linalg.norm(pts[2] - pts[1])
    return max(s1, s2) / max(min(s1, s2), 1e-6), s1 * s2


def tile(img_path, boxes, reasons, name):
    img = cv2.imread(img_path)
    h, w = img.shape[:2]
    for cid, pts in boxes:
        p = pts.astype(int)
        cv2.polylines(img, [p], True, (0, 220, 0), max(2, w // 300))
        cv2.putText(img, CLASSES[cid], tuple(p.min(0) + [0, -8]),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 600, (0, 0, 255), max(2, w // 300))
    s = TILE_W / max(h, w)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    t = np.full((TILE_H, TILE_W, 3), 40, np.uint8)
    t[:img.shape[0], :img.shape[1]] = img
    cv2.putText(t, name[:40], (4, TILE_H - 26), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    cv2.putText(t, ", ".join(reasons)[:46], (4, TILE_H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 160, 255), 1)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--max-ratio", type=float, default=1.25)
    ap.add_argument("--min-area", type=float, default=0.35)
    ap.add_argument("--max-area", type=float, default=2.8)
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    out = os.path.join(root, "work", "preview")
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(out):
        if f.startswith("CHECK_"):
            os.remove(os.path.join(out, f))

    items = []                                    # (name, group, boxes)
    area_by_cls = defaultdict(list)
    for f in sorted(os.listdir(lbl_dir)):
        if not f.endswith(".txt"):
            continue
        s = f[:-4]
        img_path = os.path.join(img_dir, s + ".jpg")
        if not os.path.exists(img_path):
            continue
        h, w = cv2.imread(img_path).shape[:2]
        boxes = read_boxes(os.path.join(lbl_dir, f), w, h)
        g = s.split("__")[0]
        items.append((s, g, boxes))
        for cid, pts in boxes:
            area_by_cls[cid].append(box_shape(pts)[1])
    med = {c: float(np.median(v)) for c, v in area_by_cls.items()}

    flagged = defaultdict(list)
    for s, g, boxes in items:
        reasons = []
        if g in CLS_ID:
            if len(boxes) != 1:
                reasons.append(f"box {len(boxes)}")
            for cid, _ in boxes:
                if cid != CLS_ID[g]:
                    reasons.append(f"cls {CLASSES[cid]}!={g}")
        for cid, pts in boxes:
            ratio, area = box_shape(pts)
            if ratio > a.max_ratio:
                reasons.append(f"ratio {ratio:.2f}")
            r = area / med[cid]
            if r < a.min_area or r > a.max_area:
                reasons.append(f"size x{r:.2f}")
        if reasons:
            flagged[g].append((s, boxes, reasons))

    total = sum(len(v) for v in flagged.values())
    print(f"검사 {len(items)}장 중 의심 {total}장")
    for g in sorted(flagged):
        print(f"\n[{g}] {len(flagged[g])}장")
        for s, _, r in flagged[g]:
            print(f"   {s}\t{', '.join(r)}")

    tiles = [tile(os.path.join(img_dir, s + ".jpg"), b, r, s)
             for g in sorted(flagged) for s, b, r in flagged[g]]
    per = COLS * ROWS
    for k in range(0, len(tiles), per):
        page = tiles[k:k + per]
        page += [np.zeros((TILE_H, TILE_W, 3), np.uint8)] * (per - len(page))
        sheet = np.vstack([np.hstack(page[r * COLS:(r + 1) * COLS]) for r in range(ROWS)])
        cv2.imwrite(os.path.join(out, f"CHECK_{k // per:02d}.jpg"), sheet)
    if tiles:
        print(f"\n미리보기 → {out}/CHECK_*.jpg")


if __name__ == "__main__":
    main()
