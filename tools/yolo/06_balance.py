#!/usr/bin/env python3
"""
06_balance.py : 글자마다 라벨 개수를 정확히 N장(기본 100)으로 맞추기

  --add   부족한 글자: raw/<글자>/ 에서 아직 안 쓴 사진을 work/images 로 추가
          (잘림·박스 못 찾음으로 몇 장 빠질 것을 대비해 부족분 + 여유분 만큼)
          → 그다음 03_autolabel.py, 05_remove_cut.py --move 실행
  --trim  넘치는 글자: 자동 라벨 사진부터 골라 removed/extra/ 로 옮겨 정확히 N장으로
          (손으로 라벨링한 seed 사진은 남김)
  옵션 없이 실행하면 현재 개수와 추가 가능한 사진 수만 보여줌

  "안 쓴 사진" = work/images 에도 없고 removed/ (하위 폴더 포함) 에도 없는 사진

사용 순서:
  python 06_balance.py                 # 현황 확인
  python 06_balance.py --add
  python 03_autolabel.py --model runs/obb/cube_v0/weights/best.pt
  python 05_remove_cut.py --move
  python 06_balance.py --trim
  python 06_balance.py                 # 전부 100인지 확인 (부족하면 --add 부터 한 번 더)
"""
import argparse
import os
import random
import shutil

import cv2

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def stem(f):
    return os.path.splitext(f)[0]


def resize_long(img, long_side):
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--target", type=int, default=100)
    ap.add_argument("--extra", type=int, default=5, help="--add 때 부족분보다 더 넣을 여유 장수")
    ap.add_argument("--long-side", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--add", action="store_true")
    g.add_argument("--trim", action="store_true")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    raw = os.path.join(root, "raw")
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    seed_dir = os.path.join(root, "seed")
    rm_dir = os.path.join(root, "removed")
    rng = random.Random(a.seed)

    used = {stem(f) for f in os.listdir(img_dir)}
    if os.path.isdir(rm_dir):
        for _, _, files in os.walk(rm_dir):
            used |= {stem(f) for f in files}
    labeled = {stem(f) for f in os.listdir(lbl_dir) if f.endswith(".txt")}
    seeds = {stem(f) for f in os.listdir(seed_dir)} if os.path.isdir(seed_dir) else set()

    print(f"{'글자':>4} {'라벨':>5} {'부족':>5} {'안 쓴 원본':>9}  동작")
    short = []
    for c in CLASSES:
        d = os.path.join(raw, c)
        if not os.path.isdir(d):
            continue
        mine = sorted(s for s in labeled if s.split("__")[0] == c)
        n = len(mine)
        unused = [f for f in sorted(os.listdir(d))
                  if f.lower().endswith(IMG_EXT) and f"{c}__{stem(f)}" not in used]
        need = a.target - n
        msg = ""

        if a.add and need > 0:
            pick = unused[:]
            rng.shuffle(pick)
            pick = pick[:need + a.extra]
            for f in pick:
                img = cv2.imread(os.path.join(d, f))
                if img is None:
                    continue
                cv2.imwrite(os.path.join(img_dir, f"{c}__{stem(f)}.jpg"),
                            resize_long(img, a.long_side), [cv2.IMWRITE_JPEG_QUALITY, 95])
            msg = f"{len(pick)}장 추가"
            if len(pick) < need:
                msg += f"  ⚠ 원본이 모자라 최대 {n + len(pick)}장까지만 가능"
                short.append(c)

        if a.trim and need < 0:
            auto = [s for s in mine if s not in seeds]
            rng.shuffle(auto)
            out = os.path.join(rm_dir, "extra")
            os.makedirs(out, exist_ok=True)
            for s in auto[:-need]:
                for src in (os.path.join(img_dir, s + ".jpg"), os.path.join(lbl_dir, s + ".txt")):
                    if os.path.exists(src):
                        shutil.move(src, os.path.join(out, os.path.basename(src)))
            msg = f"{min(-need, len(auto))}장 removed/extra 로 이동"

        if not msg:
            msg = "OK" if need == 0 else ("부족 → --add" if need > 0 else "초과 → --trim")
        print(f"{c:>4} {n:5d} {max(need, 0):5d} {len(unused):9d}  {msg}")

    if a.add:
        print("\n다음: python 03_autolabel.py --model runs/obb/cube_v0/weights/best.pt"
              "\n      python 05_remove_cut.py --move\n      python 06_balance.py --trim")
    if short:
        print(f"\n⚠ {', '.join(short)}: 원본 사진이 부족해요. 사진을 더 찍어 raw/<글자>/ 에 넣고 --add 를 다시 하세요.")


if __name__ == "__main__":
    main()
