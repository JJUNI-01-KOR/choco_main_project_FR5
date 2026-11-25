#!/usr/bin/env python3
"""
11_orient_label.py : 큐브 윗면 사진마다 "글자 위쪽이 어느 쪽인지" 표시하기 (방향 분류 모델용 라벨)

YOLO-OBB 는 글자 방향을 90° 단위로 모른다. 방향 분류 모델(12_train_orient.py)을 학습하려면
큐브마다 글자가 바로 서려면 몇 번 돌려야 하는지 한 번씩 알려줘야 한다.

화면: 큐브 크롭 (지금 고른 회전을 적용한 모습). 글자가 똑바로 읽히게 돌린 뒤 확정한다.
  d / → : 시계 방향으로 90° 돌리기        a / ← : 반시계로 90°
  space / enter : 지금 모습을 정답으로 저장하고 다음
  x : 건너뛰기 (박스가 이상하거나 글자가 안 보임. 저장 안 함)
  u : 방금 저장한 것 취소 (그 큐브로 되돌아감)
  q / esc : 종료 (저장은 매번 바로 됨. 다시 실행하면 이어서)

처음에는 직접 100~200개를 표시한다. 그다음 12_train_orient.py 로 학습하고
  python 11_orient_label.py --model orient.pt
로 다시 실행하면 모델이 미리 돌려서 보여준다. 맞으면 space 만 누르면 된다.
모델이 매우 확신하는 것은 --auto 0.99 로 묻지 않고 저장할 수도 있다 (source=auto).

저장: ~/cube_dataset/orient/labels.csv  (key, up_img_deg, source)

사용법:
  python 11_orient_label.py
  python 11_orient_label.py --model ../../runs/orient/orient.pt --auto 0.99
  python 11_orient_label.py --only box        # 상자 사진만 (또는 single)
  python 11_orient_label.py --only box --classes ABDEGLNOPRUWY123   # 쓰는 16종만
"""
import argparse
import random
import sys

import cv2
import numpy as np

from orient_common import (CLASSES, DEFAULT_CSV, DEFAULT_DATASET, append_label, iter_cubes,
                           load_labels, make_crop, up_angle_deg)

SHOW = 384


def render(crop, k, name, done, total, guess):
    img = cv2.resize(np.ascontiguousarray(np.rot90(crop, -k)), (SHOW, SHOW), interpolation=cv2.INTER_CUBIC)
    cv2.line(img, (SHOW // 2, 0), (SHOW // 2, 18), (0, 0, 255), 2)      # 위쪽 표시
    cv2.putText(img, f'{name}  {done}/{total}  ' + (guess or ''), (6, SHOW - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=DEFAULT_DATASET)
    ap.add_argument('--csv', default=DEFAULT_CSV)
    ap.add_argument('--model', default='', help='방향 분류 모델(orient.pt). 주면 미리 돌려서 보여줌')
    ap.add_argument('--auto', type=float, default=0.0, help='모델 확신도가 이 값 이상이면 묻지 않고 저장 (0=끔)')
    ap.add_argument('--only', choices=['box', 'single', ''], default='')
    ap.add_argument('--classes', default='', help='이 글자만 표시. 예: ABDEGLNOPRUWY123 (쓰는 16종)')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    labeled = load_labels(a.csv)
    todo = [c for c in iter_cubes(a.dataset) if c[0] not in labeled
            and (not a.only or (a.only == 'box') == c[0].split('/')[1].startswith('box'))
            and (not a.classes or c[1] in a.classes.upper())]
    random.Random(a.seed).shuffle(todo)
    print(f'라벨 있음 {len(labeled)}개, 남음 {len(todo)}개')

    net = None
    if a.model:
        from fr5_vision.letter_orient import load_model, predict_k
        net = load_model(a.model)

    cache = {}
    history = []
    i = 0
    while i < len(todo):
        key, name, path, poly = todo[i]
        if path not in cache:
            cache = {path: cv2.imread(path)}
        crop, r = make_crop(cache[path], poly)

        k, guess = 0, None
        if net is not None:
            k, conf = predict_k(net, crop)
            guess = f'모델 k={k} {conf:.2f}'
            if a.auto and conf >= a.auto:
                append_label(a.csv, key, up_angle_deg(r, k), 'auto')
                i += 1
                continue

        while True:
            cv2.imshow('orient (d/a 돌리기, space 저장, x 건너뛰기, u 취소, q 종료)',
                       render(crop, k, name, i, len(todo), guess))
            c = cv2.waitKey(0) & 0xFF
            if c in (ord('d'), 83):
                k = (k + 1) % 4
            elif c in (ord('a'), 81):
                k = (k - 1) % 4
            elif c in (32, 13):
                append_label(a.csv, key, up_angle_deg(r, k), 'hand')
                history.append(i)
                i += 1
                break
            elif c == ord('x'):
                i += 1
                break
            elif c == ord('u') and history:
                # CSV 는 마지막 값이 이긴다 → 취소는 줄을 지우지 않고 다시 표시하게만 한다
                i = history.pop()
                break
            elif c in (ord('q'), 27):
                cv2.destroyAllWindows()
                print(f'종료. 라벨 {len(load_labels(a.csv))}개')
                return
    cv2.destroyAllWindows()
    print(f'끝. 라벨 {len(load_labels(a.csv))}개')


if __name__ == '__main__':
    sys.exit(main())
