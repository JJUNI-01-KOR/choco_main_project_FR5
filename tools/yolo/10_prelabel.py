#!/usr/bin/env python3
"""
10_prelabel.py : 폴더의 사진을 모델로 미리 라벨링(초벌)하고, 실제 큐브 세트와 비교해 고칠 곳을 알려줌

  모드 1) 초벌 라벨링 (기본)
    python 10_prelabel.py --src ~/cube_dataset/box_seed2 --out ~/cube_dataset/box_pre2 \
        --model runs/obb/cube_box_v2/weights/best.pt
    → box_pre2/*.txt 생성 (YOLO-OBB). X-AnyLabeling에서 Upload → YOLO-OBB 로 불러와 고치기
    → box_pre2/_report.txt : 사진별로 고칠 곳 요약

  모드 2) 검사 (Export한 뒤)
    python 10_prelabel.py --check ~/cube_dataset/box_labels2
    → 사진마다 실제 세트와 개수가 맞는지 검사 (빠진 글자, 너무 많은 글자, 세트에 없는 글자)

실제 큐브 세트 (--set, 기본값):
  A B D E E G R O N Y L L W U P P 1 2 3   (19개)
  → 세트에 없는 글자(C, F, H, I, 4~9)로 나온 박스 = 확실히 틀림
  → 세트보다 많이 나온 글자(E가 3개 등) = 그중 일부가 틀림
  사진에 일부 큐브만 넣은 경우 "빠진 글자"는 정상일 수 있어요.
"""
import argparse
import os
from collections import Counter

CLASSES = [str(i) for i in range(1, 10)] + list("ABCDEFGHI") + list("RONYLWUP")
IMG_EXT = (".jpg", ".jpeg", ".png")


def parse_set(s):
    return Counter(c for c in s.upper() if not c.isspace() and c != ",")


def compare(found, want):
    """found, want: Counter of class names → (not_in_set, over, missing) 문자열"""
    not_in = [f"{c}×{n}" for c, n in sorted(found.items()) if c not in want]
    over = [f"{c} {n}/{want[c]}" for c, n in sorted(found.items()) if c in want and n > want[c]]
    miss = [f"{c}" + (f"×{want[c] - found[c]}" if want[c] - found[c] > 1 else "")
            for c in sorted(want) if found[c] < want[c]]
    return not_in, over, miss


def check(folder, want):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".txt") and not f.startswith("_"))
    total_bad = 0
    print(f"검사 {len(files)}개 파일, 기준 세트 {sum(want.values())}개\n")
    for f in files:
        found = Counter()
        for l in open(os.path.join(folder, f)):
            p = l.split()
            if len(p) == 9:
                found[CLASSES[int(p[0])]] += 1
        not_in, over, miss = compare(found, want)
        if not_in or over or miss:
            total_bad += bool(not_in or over)
            msg = []
            if not_in:
                msg.append("세트에 없음 " + ", ".join(not_in))
            if over:
                msg.append("너무 많음 " + ", ".join(over))
            if miss:
                msg.append("빠짐 " + " ".join(miss))
            print(f"{f[:-4]:<24} 박스 {sum(found.values()):2d}  " + " | ".join(msg))
    print(f"\n확실히 틀린 라벨(세트에 없음/너무 많음)이 있는 파일: {total_bad}개")
    print("'빠짐'만 있는 파일은 일부 큐브만 넣고 찍었거나 가려진 경우면 정상이에요.")


def prelabel(a, want):
    from ultralytics import YOLO
    model = YOLO(a.model)
    names = model.names
    os.makedirs(a.out, exist_ok=True)
    files = sorted(f for f in os.listdir(a.src) if f.lower().endswith(IMG_EXT))
    report = []
    for f in files:
        res = model(os.path.join(a.src, f), imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
        obb = res.obb
        lines, found = [], Counter()
        if obb is not None and len(obb):
            for k, poly in zip(obb.cls.cpu().numpy().astype(int), obb.xyxyxyxyn.cpu().numpy()):
                name = names[int(k)]
                cid = CLASSES.index(name)              # 26개 클래스 번호로 맞춤
                found[name] += 1
                lines.append(f"{cid} " + " ".join(f"{min(max(v, 0.0), 1.0):.6f}" for v in poly.flatten()))
        stem = os.path.splitext(f)[0]
        with open(os.path.join(a.out, stem + ".txt"), "w") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))
        not_in, over, miss = compare(found, want)
        report.append(f"{stem:<24} 박스 {len(lines):2d}/{sum(want.values())}  "
                      f"세트에없음[{', '.join(not_in)}]  너무많음[{', '.join(over)}]  빠짐[{' '.join(miss)}]")
    with open(os.path.join(a.out, "_report.txt"), "w") as fp:
        fp.write("\n".join(report) + "\n")
    n_box = sum(int(r.split("박스")[1].split("/")[0]) for r in report)
    print(f"{len(files)}장 초벌 라벨링 → {a.out}  (박스 {n_box}개, 장당 평균 {n_box / max(len(files), 1):.1f}개)")
    print(f"고칠 곳 요약 → {os.path.join(a.out, '_report.txt')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="사진 폴더")
    ap.add_argument("--out", help="초벌 라벨 저장 폴더 (사진 폴더 바깥)")
    ap.add_argument("--model")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--set", default="ABDEEGRONYLLWUPP123", help="실제 상자에 넣는 큐브 (중복 포함)")
    ap.add_argument("--check", help="Export한 라벨 폴더를 세트와 비교만 함")
    a = ap.parse_args()

    want = parse_set(a.set)
    if a.check:
        check(os.path.expanduser(a.check), want)
        return
    if not (a.src and a.out and a.model):
        ap.error("초벌 라벨링에는 --src, --out, --model 이 필요해요 (검사만 하려면 --check)")
    a.src, a.out = os.path.expanduser(a.src), os.path.expanduser(a.out)
    prelabel(a, want)


if __name__ == "__main__":
    main()
