#!/usr/bin/env python3
"""
02_make_dataset.py : work/images + work/labels 중 "라벨이 있는 사진"만 모아
                     train/val로 나누고 data.yaml 생성

입력:
  ~/cube_dataset/work/images/*.jpg
  ~/cube_dataset/work/labels/*.txt   (YOLO OBB 형식, 이미지와 같은 이름)

출력 (실행할 때마다 새로 만듦):
  ~/cube_dataset/dataset/images/{train,val}/
  ~/cube_dataset/dataset/labels/{train,val}/
  ~/cube_dataset/dataset/data.yaml

빈 라벨(txt는 있는데 내용이 없음) 처리:
  - 기본: 학습에서 뺌 (라벨링을 안 한 사진이 "큐브 없는 사진"으로 잘못 학습되는 것 방지)
  - 파일 이름에 "empty"가 들어 있으면(예: box__empty_01) 일부러 넣은 빈 상자 사진으로 보고 포함

나누는 규칙:
  - 글자 낱개 사진: 글자마다 val-ratio 만큼 val
  - 상자 사진(box__): val-ratio-box 만큼 val  (실제 장면 평가용이라 비율을 높게)

사용법:
  python 02_make_dataset.py
"""
import argparse
import os
import random
import shutil
from collections import defaultdict

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")


def read_label(path):
    """(형식이 맞는지, 박스 수) 반환. 한 줄 = 클래스 + 8개 좌표(0~1)"""
    with open(path) as f:
        lines = [l.split() for l in f if l.strip()]
    for p in lines:
        if len(p) != 9:
            return False, 0
        if not (0 <= int(p[0]) < len(CLASSES)):
            return False, 0
        if any(not (-0.01 <= float(v) <= 1.01) for v in p[1:]):
            return False, 0
    return True, len(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--val-ratio", type=float, default=0.10)
    ap.add_argument("--val-ratio-box", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    out = os.path.join(root, "dataset")

    groups = defaultdict(list)
    bad, empty_skipped, empty_kept, no_label_box = [], [], [], []
    for f in sorted(os.listdir(img_dir)):
        stem = os.path.splitext(f)[0]
        lbl = os.path.join(lbl_dir, stem + ".txt")
        if not os.path.exists(lbl):
            if stem.startswith("box__"):
                no_label_box.append(stem)
            continue                                  # 아직 라벨 없는 사진은 건너뜀
        ok, n = read_label(lbl)
        if not ok:
            bad.append(stem)
            continue
        if n == 0:
            if "empty" in stem.lower():
                empty_kept.append(stem)               # 일부러 넣은 빈 상자 사진
            else:
                empty_skipped.append(stem)            # 라벨링 안 된 사진 → 제외
                continue
        groups[stem.split("__")[0]].append(stem)

    if os.path.exists(out):
        shutil.rmtree(out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(out, "images", s))
        os.makedirs(os.path.join(out, "labels", s))

    rng = random.Random(a.seed)
    count = {"train": 0, "val": 0}
    for g, stems in sorted(groups.items()):
        rng.shuffle(stems)
        ratio = a.val_ratio_box if g == "box" else a.val_ratio
        n_val = max(1, round(len(stems) * ratio)) if len(stems) >= 5 else 0
        for i, stem in enumerate(stems):
            s = "val" if i < n_val else "train"
            shutil.copy(os.path.join(img_dir, stem + ".jpg"),
                        os.path.join(out, "images", s, stem + ".jpg"))
            shutil.copy(os.path.join(lbl_dir, stem + ".txt"),
                        os.path.join(out, "labels", s, stem + ".txt"))
            count[s] += 1
        print(f"[{g:>3}] {len(stems):4d}장 (val {n_val})")

    with open(os.path.join(out, "data.yaml"), "w") as f:
        f.write(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            f.write(f'  {i}: "{c}"\n')

    print(f"\ntrain {count['train']}장, val {count['val']}장")
    if bad:
        print(f"⚠ 형식 오류로 제외 {len(bad)}장: {', '.join(bad[:5])}{' ...' if len(bad) > 5 else ''}")
    if empty_skipped:
        print(f"⚠ 빈 라벨이라 제외 {len(empty_skipped)}장 (라벨링 안 된 사진): "
              f"{', '.join(empty_skipped[:5])}{' ...' if len(empty_skipped) > 5 else ''}")
    if empty_kept:
        print(f"빈 상자 사진으로 포함 {len(empty_kept)}장 (이름에 empty)")
    if no_label_box:
        print(f"라벨 파일이 아직 없는 상자 사진 {len(no_label_box)}장 (학습에 안 들어감)")
    print("data.yaml →", os.path.join(out, "data.yaml"))


if __name__ == "__main__":
    main()
