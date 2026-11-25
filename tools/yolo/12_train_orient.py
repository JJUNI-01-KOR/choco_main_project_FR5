#!/usr/bin/env python3
"""
12_train_orient.py : 글자 위쪽 방향 분류 모델 학습 (11_orient_label.py 로 만든 라벨 사용)

입력: 큐브 윗면 크롭 (96x96, 흑백) → 출력: 시계 방향으로 90° 를 몇 번(k=0~3) 돌리면 글자가 서는가.
라벨은 "바로 선 크롭" 하나만 있으면 된다. 학습 때 0/90/180/270° 로 돌려 넣으면서 정답을 계산한다.
  (밝기·살짝 기울임·크기·흐림·노이즈도 섞어 휴대폰 사진과 D435 화면 차이를 줄인다)

검증은 사진 단위로 나눈다 (같은 사진의 큐브가 학습과 검증에 같이 들어가지 않게).
출력: --out (기본 ~/cube_dataset/orient/orient.pt, state_dict) + 글자별 정확도 표.
  이 파일은 커밋하지 않는다 (models/README.md 의 Release 방식으로 공유).

사용법:
  python 12_train_orient.py
  python 12_train_orient.py --epochs 60 --device cuda
"""
import argparse
import os
import random
import zlib

import cv2
import numpy as np
import torch
import torch.nn as nn

from orient_common import (CROP, DEFAULT_CSV, DEFAULT_DATASET, iter_cubes, k_from_angle,
                           load_labels, make_crop)
from fr5_vision.letter_orient import OrientNet, to_tensor

DEFAULT_OUT = os.path.expanduser('~/cube_dataset/orient/orient.pt')


def build_upright(dataset, labels):
    """라벨 있는 큐브 → [(사진 키, 글자, 바로 선 크롭)]"""
    items, cache = [], {}
    for key, name, path, poly in iter_cubes(dataset):
        if key not in labels:
            continue
        if path not in cache:
            cache = {path: cv2.imread(path)}
        crop, r = make_crop(cache[path], poly)
        k = k_from_angle(labels[key], r)
        items.append((key.rsplit('/', 1)[0], name, np.ascontiguousarray(np.rot90(crop, -k))))
    return items


def augment(img, rng):
    """바로 선 크롭 → 살짝 흔든 크롭 (회전은 90° 배수가 아닌 ±10° 이내만)."""
    s = img.shape[0]
    ang = rng.uniform(-10, 10)
    scale = rng.uniform(0.9, 1.1)
    m = cv2.getRotationMatrix2D((s / 2 + rng.uniform(-4, 4), s / 2 + rng.uniform(-4, 4)), ang, scale)
    out = cv2.warpAffine(img, m, (s, s), borderMode=cv2.BORDER_REPLICATE)
    out = out.astype(np.float32) * rng.uniform(0.6, 1.4) + rng.uniform(-40, 40)
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 1.5))
    out += np.random.default_rng(rng.randrange(1 << 30)).normal(0, rng.uniform(0, 8), out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def sample(item_img, rng, train=True):
    """(바로 선 크롭) → (돌린 크롭, 정답 k)"""
    img = augment(item_img, rng) if train else item_img
    j = rng.randrange(4)
    return np.ascontiguousarray(np.rot90(img, -j)), (4 - j) % 4


def batches(items, size, rng, train):
    idx = list(range(len(items)))
    if train:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        xs, ys = zip(*[sample(items[n][2], rng, train) for n in idx[i:i + size]])
        yield to_tensor(list(xs)), torch.tensor(ys)


def evaluate(net, items, device, repeats=4):
    """네 방향 모두로 돌려 본 정확도. 글자별 표도 함께."""
    net.eval()
    rng = random.Random(0)
    hit, tot = {}, {}
    with torch.no_grad():
        for _ in range(repeats):
            for n in range(0, len(items), 64):
                chunk = items[n:n + 64]
                xs, ys = zip(*[sample(c[2], rng, False) for c in chunk])
                pred = net(to_tensor(list(xs)).to(device)).argmax(1).cpu().numpy()
                for c, p, y in zip(chunk, pred, ys):
                    tot[c[1]] = tot.get(c[1], 0) + 1
                    hit[c[1]] = hit.get(c[1], 0) + int(p == y)
    return sum(hit.values()) / max(sum(tot.values()), 1), {k: hit[k] / tot[k] for k in sorted(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=DEFAULT_DATASET)
    ap.add_argument('--csv', default=DEFAULT_CSV)
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    labels = load_labels(a.csv)
    items = build_upright(a.dataset, labels)
    if len(items) < 40:
        raise SystemExit(f'라벨이 너무 적다 ({len(items)}개). 11_orient_label.py 로 더 표시하세요 (100개 이상 권장)')
    # 사진 단위로 20 % 검증 (파일 이름 해시라서 라벨을 더 달아도 나뉨이 안 바뀐다)
    val_mask = [zlib.crc32(it[0].encode()) % 5 == 0 for it in items]
    train = [it for it, v in zip(items, val_mask) if not v]
    val = [it for it, v in zip(items, val_mask) if v]
    print(f'큐브 {len(items)}개 → 학습 {len(train)}, 검증 {len(val)}')

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    net = OrientNet.build().to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * ((len(train) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps)
    best = -1.0
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    for ep in range(a.epochs):
        net.train()
        loss_sum = 0.0
        for x, y in batches(train, a.batch, rng, True):
            loss = nn.functional.cross_entropy(net(x.to(a.device)), y.to(a.device), label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += float(loss.detach())
        if val and (ep % 5 == 4 or ep == a.epochs - 1):
            acc, _ = evaluate(net, val, a.device)
            print(f'epoch {ep + 1:3d}  loss {loss_sum:.2f}  검증 정확도 {acc:.1%}')
            if acc >= best:
                best = acc
                torch.save(net.state_dict(), a.out)
    if not val:
        torch.save(net.state_dict(), a.out)
    net.load_state_dict(torch.load(a.out, map_location=a.device))
    if val:
        acc, per = evaluate(net, val, a.device)
        print(f'\n최종(가장 좋은 모델) 검증 정확도 {acc:.1%}  → {a.out}')
        print('글자별:', '  '.join(f'{k} {v:.0%}' for k, v in per.items()))


if __name__ == '__main__':
    main()
