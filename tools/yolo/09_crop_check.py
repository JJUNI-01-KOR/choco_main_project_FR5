#!/usr/bin/env python3
"""
09_crop_check.py : 특정 클래스로 라벨링된 큐브만 잘라서 한 장에 모아 보기 (라벨 실수 찾기용)

  예) 6과 9가 헷갈릴 때 → 6으로 라벨링된 큐브 전부, 9로 라벨링된 큐브 전부를 따로 모아 봄
      "6" 판에 9가 섞여 있으면 라벨 실수

  큐브마다 박스 각도만큼 돌려 똑바로 편 뒤 4배 확대해서 보여줌
  (90° 단위 방향은 알 수 없으니, 밑줄 위치로 6/9를 판단하세요)

출력:
  ~/cube_dataset/work/preview/CROP_<클래스>.jpg
  각 칸 아래: 파일 이름 + 몇 번째 줄인지 (틀린 라벨을 고칠 때 사용)

사용법:
  python 09_crop_check.py --classes 6 9
  python 09_crop_check.py --classes 1 I --only-box       # 상자 사진만
"""
import argparse
import os

import cv2
import numpy as np

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
CELL, COLS = 160, 8


def crop_obb(img, pts, pad=1.15):
    rect = cv2.minAreaRect(pts.astype(np.float32))
    (cx, cy), (w, h), ang = rect
    side = int(max(w, h) * pad)
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    x0, y0 = max(x0, 0), max(y0, 0)
    c = rot[y0:y0 + side, x0:x0 + side]
    if c.size == 0:
        return None
    return cv2.resize(c, (CELL, CELL), interpolation=cv2.INTER_CUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--classes", nargs="+", default=["6", "9"])
    ap.add_argument("--only-box", action="store_true", help="상자 사진(box__)만")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    out = os.path.join(root, "work", "preview")
    os.makedirs(out, exist_ok=True)

    want = {CLASSES.index(c): c for c in a.classes}
    tiles = {c: [] for c in a.classes}
    for f in sorted(os.listdir(lbl_dir)):
        if not f.endswith(".txt") or (a.only_box and not f.startswith("box__")):
            continue
        s = f[:-4]
        img = None
        for li, l in enumerate(open(os.path.join(lbl_dir, f)), 1):
            p = l.split()
            if len(p) != 9 or int(p[0]) not in want:
                continue
            if img is None:
                img = cv2.imread(os.path.join(img_dir, s + ".jpg"))
                if img is None:
                    break
            h, w = img.shape[:2]
            pts = np.array(p[1:], float).reshape(4, 2) * [w, h]
            c = crop_obb(img, pts)
            if c is None:
                continue
            t = np.full((CELL + 30, CELL, 3), 40, np.uint8)
            t[:CELL] = c
            cv2.putText(t, s.replace("box__live_", "b")[-14:], (3, CELL + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1)
            cv2.putText(t, f"line {li}", (3, CELL + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1)
            tiles[want[int(p[0])]].append(t)

    for c, ts in tiles.items():
        if not ts:
            print(f"[{c}] 라벨 없음")
            continue
        rows = (len(ts) + COLS - 1) // COLS
        ts += [np.zeros_like(ts[0])] * (rows * COLS - len(ts))
        sheet = np.vstack([np.hstack(ts[r * COLS:(r + 1) * COLS]) for r in range(rows)])
        cv2.putText(sheet, f"labeled as {c}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        path = os.path.join(out, f"CROP_{c}.jpg")
        cv2.imwrite(path, sheet)
        print(f"[{c}] {len([t for t in ts if t.any()])}개 → {path}")


if __name__ == "__main__":
    main()
