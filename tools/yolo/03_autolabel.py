#!/usr/bin/env python3
"""
03_autolabel.py : 1차 모델로 아직 라벨이 없는 사진에 라벨을 자동으로 달기

  - 글자 낱개 사진 (A__xxx.jpg): 가장 확실한 박스 1개만 쓰고,
    클래스는 모델 예측이 아니라 "파일 이름의 글자"로 고정 → 글자는 틀릴 수 없음
  - 상자 사진 (box__xxx.jpg): 모델이 찾은 박스·글자를 모두 저장
    → X-AnyLabeling에서 틀린 것만 고치기

이미 라벨(txt)이 있는 사진은 건드리지 않음 (사람이 만든 라벨 보호)

출력:
  ~/cube_dataset/work/labels/*.txt
  ~/cube_dataset/work/review.txt   ← 꼭 눈으로 확인할 사진 목록

사용법:
  python 03_autolabel.py --model runs/obb/cube_v0/weights/best.pt
"""
import argparse
import os

from ultralytics import YOLO

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
CLS_ID = {c: i for i, c in enumerate(CLASSES)}


def line(cls_id, poly):
    return f"{cls_id} " + " ".join(f"{v:.6f}" for v in poly.flatten())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/cube_dataset")
    ap.add_argument("--model", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--review-conf", type=float, default=0.6,
                    help="이보다 신뢰도가 낮으면 확인 목록에 추가")
    a = ap.parse_args()

    root = os.path.expanduser(a.root)
    img_dir = os.path.join(root, "work", "images")
    lbl_dir = os.path.join(root, "work", "labels")
    os.makedirs(lbl_dir, exist_ok=True)
    model = YOLO(a.model)

    todo = [f for f in sorted(os.listdir(img_dir))
            if not os.path.exists(os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt"))]
    print(f"라벨 없는 사진 {len(todo)}장 자동 라벨링 시작")

    review, n_done = [], 0
    for f in todo:
        stem = os.path.splitext(f)[0]
        prefix = stem.split("__")[0]
        res = model(os.path.join(img_dir, f), imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        obb = res.obb
        n = 0 if obb is None else len(obb)

        if prefix in CLS_ID:                         # 글자 낱개 사진
            if n == 0:
                review.append(f"{f}\t박스 못 찾음 (직접 라벨링)")
                continue
            best = int(obb.conf.argmax())
            conf = float(obb.conf[best])
            pred = CLASSES[int(obb.cls[best])]
            poly = obb.xyxyxyxyn[best].cpu().numpy()
            lines = [line(CLS_ID[prefix], poly)]
            if conf < a.review_conf:
                review.append(f"{f}\t신뢰도 낮음 {conf:.2f}")
            elif pred != prefix:
                review.append(f"{f}\t모델은 {pred}로 봄 (헷갈리는 글자 후보)")
            if n > 1:
                review.append(f"{f}\t박스 {n}개 검출 (1개만 저장함, 확인)")
        else:                                        # 상자 사진
            lines = [line(int(c), p) for c, p in
                     zip(obb.cls.cpu().numpy(), obb.xyxyxyxyn.cpu().numpy())] if n else []
            review.append(f"{f}\t상자 사진: 박스 {n}개 (전부 확인)")

        with open(os.path.join(lbl_dir, stem + ".txt"), "w") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))
        n_done += 1

    with open(os.path.join(root, "work", "review.txt"), "w") as fp:
        fp.write("\n".join(review) + "\n")
    print(f"라벨 저장 {n_done}장, 확인 필요 {len(review)}장 → work/review.txt")


if __name__ == "__main__":
    main()
