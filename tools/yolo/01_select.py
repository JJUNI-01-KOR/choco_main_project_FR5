#!/usr/bin/env python3
"""
01_select.py : 글자별 사진 1000장 중 흐린 사진·거의 같은 사진을 빼고 N장만 골라 작업 폴더로 복사

입력 구조 (글자별 폴더):
  ~/cube_dataset/raw/A/*.jpg, raw/B/..., raw/1/..., raw/9/...
  ~/cube_dataset/raw/box/*.jpg        (18개 큐브가 상자에 담긴 사진, 있으면)

출력:
  ~/cube_dataset/work/images/A__IMG_0955.jpg   ← 파일 이름 앞에 글자(클래스)가 붙음
  ~/cube_dataset/work/images/box__IMG_1001.jpg

사용법:
  python 01_select.py --per-class 200
"""
import argparse
import os
import shutil

import cv2
import numpy as np

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def blur_score(gray):
    """라플라시안 분산: 값이 작을수록 흐린 사진"""
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def dhash(gray, size=16):
    """작게 줄여서 밝기 차이로 만든 지문. 비슷한 사진은 지문도 비슷함"""
    small = cv2.resize(gray, (size + 1, size))
    return (small[:, 1:] > small[:, :-1]).flatten()


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return img
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def select_folder(src_dir, prefix, out_dir, n_keep, blur_th, dup_th, long_side):
    files = sorted(f for f in os.listdir(src_dir) if f.lower().endswith(IMG_EXT))
    kept, hashes = [], []
    n_blur = n_dup = 0
    for f in files:
        img = cv2.imread(os.path.join(src_dir, f))
        if img is None:
            continue
        small = resize_long(img, 640)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if blur_score(gray) < blur_th:
            n_blur += 1
            continue
        h = dhash(gray)
        if any(np.count_nonzero(h != k) < dup_th for k in hashes):
            n_dup += 1
            continue
        hashes.append(h)
        kept.append(f)

    # 남은 사진 중 n_keep장을 시간 순서대로 고르게 뽑기 (앞쪽만 몰리지 않게)
    if len(kept) > n_keep:
        idx = np.linspace(0, len(kept) - 1, n_keep).round().astype(int)
        kept = [kept[i] for i in idx]

    for f in kept:
        img = resize_long(cv2.imread(os.path.join(src_dir, f)), long_side)
        name = f"{prefix}__{os.path.splitext(f)[0]}.jpg"
        cv2.imwrite(os.path.join(out_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"[{prefix:>3}] 전체 {len(files):4d}  흐림 제외 {n_blur:4d}  "
          f"중복 제외 {n_dup:4d}  → 선택 {len(kept):4d}")
    return len(kept)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--per-class", type=int, default=200, help="글자당 고를 장수")
    ap.add_argument("--box-keep", type=int, default=1000, help="상자 사진은 거의 다 사용")
    ap.add_argument("--blur-th", type=float, default=10.0,
                    help="이 값보다 흐리면 제외. 흰 배경 사진은 점수가 낮게 나옴(예시 사진 약 17). "
                         "너무 많이 빠지면 낮추고, 흐린 사진이 남으면 올리기")
    ap.add_argument("--dup-th", type=int, default=12,
                    help="지문 차이가 이보다 작으면 중복으로 보고 제외 (0~256)")
    ap.add_argument("--long-side", type=int, default=1280, help="저장할 때 긴 변 크기")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    raw = os.path.join(root, "raw")
    out = os.path.join(root, "work", "images")
    os.makedirs(out, exist_ok=True)

    total = 0
    for c in CLASSES:
        d = os.path.join(raw, c)
        if not os.path.isdir(d):
            print(f"[{c:>3}] 폴더 없음: {d}")
            continue
        total += select_folder(d, c, out, a.per_class, a.blur_th, a.dup_th, a.long_side)

    box = os.path.join(raw, "box")
    if os.path.isdir(box):
        total += select_folder(box, "box", out, a.box_keep, a.blur_th, a.dup_th, a.long_side)

    print(f"\n총 {total}장 → {out}")


if __name__ == "__main__":
    main()
