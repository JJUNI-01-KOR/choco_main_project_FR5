#!/usr/bin/env python3
"""
05_remove_cut.py : 큐브가 사진 밖으로 잘린 라벨을 찾아서 빼기

판단 기준:
  박스 꼭짓점 중 하나라도 화면 가장자리(margin 이내)에 닿거나 밖으로 나가면 "잘린 큐브"
  (X-AnyLabeling이 좌표를 0~1로 잘라서 내보내도 0이나 1에 붙어 있으므로 잡힘)

동작:
  기본      → 목록만 출력 (아무것도 안 바꿈)
  --move    → 사진·라벨을 ~/cube_dataset/removed/ 로 옮김 (삭제 아님, 되돌릴 수 있음)
              seed 폴더의 같은 사진과 X-AnyLabeling json도 함께 옮김

주의:
  상자 사진(box__)은 여러 큐브 중 하나만 잘려도 사진 전체를 빼면 손해라서 목록에만 표시하고
  옮기지 않음 → X-AnyLabeling에서 잘린 큐브 박스만 지우기

사용법:
  python 05_remove_cut.py              # 먼저 목록 확인
  python 05_remove_cut.py --move       # 옮기기
"""
import argparse
import os
import shutil


def is_cut(label_path, margin):
    with open(label_path) as f:
        for l in f:
            p = l.split()
            if len(p) != 9:
                continue
            for v in map(float, p[1:]):
                if v <= margin or v >= 1 - margin:
                    return True
    return False


def move(src, dst_dir):
    if os.path.exists(src):
        os.makedirs(dst_dir, exist_ok=True)
        shutil.move(src, os.path.join(dst_dir, os.path.basename(src)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--margin", type=float, default=0.003,
                    help="가장자리에서 이 비율 이내면 잘린 것으로 봄 (0.003 = 1280px 기준 약 4px)")
    ap.add_argument("--move", action="store_true", help="실제로 removed 폴더로 옮기기")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    seed_dir = os.path.join(root, "seed")
    rm_dir = os.path.join(root, "removed")

    cut_single, cut_box = [], []
    for f in sorted(os.listdir(lbl_dir)):
        if not f.endswith(".txt"):
            continue
        if is_cut(os.path.join(lbl_dir, f), a.margin):
            stem = f[:-4]
            (cut_box if stem.startswith("box__") else cut_single).append(stem)

    print(f"잘린 큐브가 있는 낱개 사진: {len(cut_single)}장")
    for s in cut_single:
        print("  ", s)
    if cut_box:
        print(f"\n잘린 큐브가 있는 상자 사진: {len(cut_box)}장 (옮기지 않음, 해당 박스만 지우기)")
        for s in cut_box:
            print("  ", s)

    if not a.move:
        print("\n확인 후 옮기려면: python 05_remove_cut.py --move")
        return

    for s in cut_single:
        move(os.path.join(img_dir, s + ".jpg"), os.path.join(rm_dir, "images"))
        move(os.path.join(lbl_dir, s + ".txt"), os.path.join(rm_dir, "labels"))
        move(os.path.join(seed_dir, s + ".jpg"), os.path.join(rm_dir, "seed"))
        move(os.path.join(seed_dir, s + ".json"), os.path.join(rm_dir, "seed"))
    print(f"\n{len(cut_single)}장을 {rm_dir} 로 옮겼어요. 되돌리려면 다시 제자리로 옮기면 돼요.")


if __name__ == "__main__":
    main()
