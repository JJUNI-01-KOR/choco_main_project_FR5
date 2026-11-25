"""11_orient_label.py, 12_train_orient.py 가 같이 쓰는 함수 (글자 위쪽 방향 분류용).

라벨(labels.csv)은 "글자 위쪽이 사진에서 가리키는 각도"로 저장한다. 크롭 축 기준의 k 가 아니라
각도로 두면, 나중에 박스 각도(r)가 90° 뒤집혀 나와도 같은 라벨을 쓸 수 있다.
"""
import csv
import glob
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'fr5_vision'))
from fr5_vision.letter_orient import CROP, crop_cube, up_angle_deg     # noqa: E402,F401

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
DEFAULT_DATASET = os.path.expanduser('~/cube_dataset/dataset')
DEFAULT_CSV = os.path.expanduser('~/cube_dataset/orient/labels.csv')


def poly_to_xywhr(poly_px):
    """꼭짓점 4개(px) → (cx, cy, w, h, r[rad]). 크롭 축은 minAreaRect 기준."""
    (cx, cy), (w, h), ang = cv2.minAreaRect(poly_px.astype(np.float32))
    return cx, cy, w, h, math.radians(ang)


def iter_cubes(dataset=DEFAULT_DATASET, splits=('train', 'val')):
    """(키, 클래스 이름, 사진 경로, xywhr) 를 차례로. 키 = 'split/파일/줄번호'."""
    for split in splits:
        for lab in sorted(glob.glob(os.path.join(dataset, 'labels', split, '*.txt'))):
            stem = os.path.splitext(os.path.basename(lab))[0]
            img = os.path.join(dataset, 'images', split, stem + '.jpg')
            if not os.path.exists(img):
                continue
            for n, line in enumerate(open(lab)):
                v = line.split()
                if len(v) != 9:
                    continue
                yield f'{split}/{stem}/{n}', CLASSES[int(v[0])], img, np.array(v[1:], float).reshape(4, 2)


def load_labels(path=DEFAULT_CSV):
    """{키: 글자 위쪽 사진 각도[deg]}. 같은 키가 여러 번 있으면 마지막 값."""
    out = {}
    if os.path.exists(path):
        with open(path, newline='') as f:
            for row in csv.DictReader(f):
                out[row['key']] = float(row['up_img_deg'])
    return out


def append_label(path, key, up_deg, source='hand'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['key', 'up_img_deg', 'source'])
        w.writerow([key, f'{up_deg:.2f}', source])


def make_crop(img, poly_norm):
    """사진 전체와 정규화 꼭짓점 → (크롭, r)."""
    h, w = img.shape[:2]
    xywhr = poly_to_xywhr(poly_norm * [w, h])
    return crop_cube(img, xywhr, size=CROP), xywhr[4]


def k_from_angle(up_deg, r):
    """저장된 각도 → 이 크롭 기준의 k (0~3)."""
    best = min(range(4), key=lambda k: abs((up_angle_deg(r, k) - up_deg + 180) % 360 - 180))
    return best
