#!/usr/bin/env python3
"""
00_sort.py : 글자가 섞여 있는 사진 폴더를 키보드로 빠르게 글자별 폴더에 나누기

  사진이 한 장씩 뜨면 해당 글자 키를 누름 → 그 글자 폴더로 "복사" (원본은 그대로)

  키:
    a ~ i   → A ~ I 폴더
    1 ~ 9   → 1 ~ 9 폴더
    x       → 버리기 (흐림, 큐브 안 보임, 옆면만 보임 등)
    z       → 바로 전 사진 되돌리기
    q / ESC → 종료 (다음에 실행하면 이어서 진행)

  ※ 키보드를 "영문" 상태로 두세요. 한글 입력 상태면 키가 안 먹어요.

출력:
  ~/cube_dataset/raw/A/, raw/B/, ...
  ~/cube_dataset/raw/_sort_log.csv   ← 어떤 사진을 어디로 보냈는지 기록 (이어하기용)

사용법:
  python 00_sort.py --src ~/Desktop/"alphabet dataset"
  python 00_sort.py --src ~/Desktop/"alphabet dataset" --target 150   # 글자당 150장 모이면 표시
"""
import argparse
import csv
import os
import shutil

import cv2
import numpy as np

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
KEYMAP = {ord(c.lower()): c for c in CLASSES}       # 'a'→A, '1'→1
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
WIN = "sort  (a~i / 1~9 = class,  x = skip,  z = undo,  q = quit)"


def load_log(path):
    done = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            done = [tuple(r) for r in csv.reader(f) if len(r) == 3]
    return done


def save_log(path, done):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(done)


def counts(done):
    c = {k: 0 for k in CLASSES}
    for _, cls, _ in done:
        if cls in c:
            c[cls] += 1
    return c


def show(img, idx, total, cnt, target, fname):
    h, w = img.shape[:2]
    s = 800 / max(h, w)
    view = cv2.resize(img, (int(w * s), int(h * s)))
    panel = np.full((view.shape[0], 260, 3), 30, np.uint8)
    y = 30
    cv2.putText(panel, f"{idx + 1} / {total}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y += 20
    cv2.putText(panel, fname[:28], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)
    for c in CLASSES:
        n = cnt[c]
        if n == 0 and c not in "ABCDEFGHI":
            continue                                  # 안 쓰는 글자는 숨김
        y += 28
        color = (0, 220, 0) if target and n >= target else (255, 255, 255)
        cv2.putText(panel, f"{c}: {n}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow(WIN, np.hstack([view, panel]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="섞여 있는 사진 폴더")
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--target", type=int, default=0, help="글자당 목표 장수 (채우면 초록색)")
    a = ap.parse_args()

    src = os.path.expanduser(a.src)
    raw = os.path.join(os.path.expanduser(a.root), "raw")
    os.makedirs(raw, exist_ok=True)
    log_path = os.path.join(raw, "_sort_log.csv")

    files = sorted(f for f in os.listdir(src) if f.lower().endswith(IMG_EXT))
    done = load_log(log_path)
    done_names = {d[0] for d in done}
    todo = [f for f in files if f not in done_names]
    print(f"전체 {len(files)}장, 이미 분류 {len(done)}장, 남은 {len(todo)}장")

    i = 0
    while i < len(todo):
        f = todo[i]
        img = cv2.imread(os.path.join(src, f))
        if img is None:
            print("읽기 실패, 건너뜀:", f)
            i += 1
            continue
        show(img, len(done), len(files), counts(done), a.target, f)
        k = cv2.waitKey(0) & 0xFF

        if k in (ord("q"), 27):
            break
        if k == ord("z"):                             # 되돌리기
            if done:
                name, cls, dst = done.pop()
                if cls != "skip" and os.path.exists(dst):
                    os.remove(dst)
                if name in todo[:i]:
                    i = todo.index(name)
                else:
                    todo.insert(i, name)
                save_log(log_path, done)
            continue
        if k == ord("x"):
            done.append((f, "skip", ""))
        elif k in KEYMAP:
            cls = KEYMAP[k]
            d = os.path.join(raw, cls)
            os.makedirs(d, exist_ok=True)
            dst = os.path.join(d, f)
            shutil.copy2(os.path.join(src, f), dst)
            done.append((f, cls, dst))
        else:
            continue                                  # 다른 키는 무시 (한글 입력 상태 확인)
        save_log(log_path, done)
        i += 1

    cv2.destroyAllWindows()
    c = counts(done)
    print("\n분류 결과:", ", ".join(f"{k}={v}" for k, v in c.items() if v))
    print("버린 사진:", sum(1 for d in done if d[1] == "skip"))


if __name__ == "__main__":
    main()