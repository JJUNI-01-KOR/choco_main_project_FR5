#!/usr/bin/env python3
"""
15_pick_check.py : 이 장면에서 주문한 글자를 집을 수 있는지 (로봇 없이) 확인하기

YOLO-OBB 로 큐브를 찾고 → 글자 위쪽(orient.pt) → 잡기 판정(grasp_checker)을 해서, 큐브마다 세 가지로 나눈다.
  DIRECT  (초록) : 글자 위·아래 면이 열림 → 바로 집어서 놓으면 글자가 선다
  REGRASP (주황) : 좌·우 면만 열림 → 집어서 빈 자리에 내려놓고 다시 잡아야 한다
  BLOCKED (빨강) : 두 축 다 막힘 → 먼저 밀어서 틈을 만들어야 한다
  회색           : 주문에 필요 없는 글자
그리고 주문(--word, --digit)에 필요한 글자마다 지금 집을 큐브 하나(노란 굵은 박스, PICK)를 고른다.
선택 기준: DIRECT 먼저, 같은 종류끼리는 다른 큐브에서 가장 먼 것 (옆 큐브를 덜 건드림).

화면 아래 표: 주문 글자별 필요 개수 / 직접 / 재잡기 / 막힘, 그리고 밀지 않고 채울 수 있는지.

사용법 (저장한 장면):
  python 15_pick_check.py --model best.pt --orient orient.pt --word YELLOW --digit 2 \
      --color ~/cube_dataset/grasp/color_HHMMSS.png --depth ~/cube_dataset/grasp/color_HHMMSS_depth.npy \
      --fx $(cat ~/cube_dataset/grasp/color_HHMMSS.fx)
  카메라 라이브: --color/--depth 없이 실행. s = 저장, q = 종료
"""
import argparse
import math
import os
import sys
import time
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO

from orient_common import CROP
from smooth import DepthMedian, FaceTracker, dedup
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'fr5_task'))
from fr5_task.letter_select import (BLOCKED, DIRECT, REGRASP, Candidate, can_finish, choose,   # noqa: E402
                                    open_faces, summarize)
from fr5_vision.grasp_checker import check_cube, fit_floor, roi_mask_from_cubes              # noqa: E402
from fr5_vision.letter_orient import crop_cube, load_model, predict_k, up_angle_deg           # noqa: E402

COLOR = {DIRECT: (0, 200, 0), REGRASP: (0, 165, 255), BLOCKED: (0, 0, 255)}
PROFILES = [(848, 480, 15), (640, 480, 30), (640, 480, 15), (848, 480, 30), (1280, 720, 15)]


def analyse(bgr, depth_m, fx, yolo, net, conf, imgsz, tracker=None):
    """검출 + 방향 + 잡기 판정 → Candidate 목록. 못 찾으면 ([], 이유)."""
    res = yolo(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    found = []
    if res.obb is not None and len(res.obb):
        for (cx, cy, w, h, r), c, k in zip(res.obb.xywhr.cpu().numpy(), res.obb.conf.cpu().numpy(),
                                           res.obb.cls.cpu().numpy().astype(int)):
            found.append(((float(cx), float(cy), float(w), float(h), float(r)), yolo.names[k], float(c)))
    found = [(xywhr, name) for xywhr, name, _ in dedup(found)]     # 같은 자리에 겹친 검출은 하나만
    if not found:
        return [], 'no cube'
    try:
        floor = fit_floor(depth_m, roi_mask_from_cubes(depth_m.shape, [f[0] for f in found]))
    except ValueError as e:
        return [], f'floor fit failed: {e}'
    cands = []
    if tracker is not None:
        tracker.begin()
    for xywhr, name in found:
        chk = check_cube(depth_m, floor, xywhr, fx)
        blocked = tracker.stable(xywhr[0], xywhr[1], chk.faces) if tracker is not None else chk.blocked
        kk, pk = predict_k(net, crop_cube(bgr, xywhr, size=CROP))
        up = up_angle_deg(xywhr[4], kk)
        ud, lr = open_faces(up, math.degrees(xywhr[4]), not (blocked[0] or blocked[1]),
                            not (blocked[2] or blocked[3]))
        cands.append(Candidate(name, xywhr[0], xywhr[1], ud, lr, ref=(xywhr, up, pk)))
    if tracker is not None:
        tracker.end()
    return cands, ''


def draw(bgr, cands, needed, pick):
    vis = bgr.copy()
    for c in cands:
        (cx, cy, w, h, r), up, pk = c.ref
        wanted = needed.get(c.label, 0) > 0
        color = COLOR[c.kind] if wanted else (150, 150, 150)
        box = cv2.boxPoints(((cx, cy), (w, h), math.degrees(r))).astype(int)
        cv2.polylines(vis, [box], True, color, 3 if wanted else 1)
        tip = (int(cx + 0.7 * w * math.cos(math.radians(up))), int(cy + 0.7 * w * math.sin(math.radians(up))))
        cv2.arrowedLine(vis, (int(cx), int(cy)), tip, color, 2, tipLength=0.35)
        cv2.putText(vis, c.label, (int(cx) - 8, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 3)
        cv2.putText(vis, c.label, (int(cx) - 8, int(cy) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    if pick is not None:
        (cx, cy, w, h, r), _, _ = pick.ref
        box = cv2.boxPoints(((cx, cy), (w, h), math.degrees(r))).astype(int)
        cv2.polylines(vis, [box], True, (0, 255, 255), 6)
        cv2.putText(vis, 'PICK', (int(cx) - 22, int(cy) - int(h * 0.8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 255), 3)
    return vis


def report_ascii(cands, needed, pick):
    """화면(cv2.putText)은 한글을 못 그려서 영어로 쓴다."""
    lines = [f"{'ltr':<4}{'need':>5}{'direct':>8}{'regrasp':>9}{'blocked':>9}"]
    for label, s in summarize(cands, needed).items():
        lines.append(f"{label:<4}{s['need']:>5}{s[DIRECT]:>8}{s[REGRASP]:>9}{s[BLOCKED]:>9}")
    short = can_finish(cands, needed)
    lines.append('OK: order can be filled without pushing' if not short else
                 'PUSH NEEDED: short ' + ', '.join(f'{k} x{v}' for k, v in short.items()))
    lines.append(f'pick: {pick.label} ({pick.kind})' if pick is not None else 'pick: none')
    return lines


def report(cands, needed, pick):
    lines = [f"{'글자':<4}{'필요':>4}{'직접':>6}{'재잡기':>7}{'막힘':>6}"]
    for label, s in summarize(cands, needed).items():
        lines.append(f"{label:<4}{s['need']:>4}{s[DIRECT]:>6}{s[REGRASP]:>7}{s[BLOCKED]:>6}")
    short = can_finish(cands, needed)
    lines.append('→ 밀지 않고 주문을 채울 수 있다' if not short else
                 '→ 밀어야 한다 (부족: ' + ', '.join(f'{k} {v}개' for k, v in short.items()) + ')')
    if pick is not None:
        lines.append(f'지금 집을 큐브: {pick.label} ({pick.kind}, 화면 {pick.x:.0f}, {pick.y:.0f})')
    else:
        lines.append('지금 집을 수 있는 큐브가 없다')
    return lines


def open_camera(profiles):
    import pyrealsense2 as rs
    for w, h, fps in profiles:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(3000)
        except RuntimeError as e:
            print(f'  {w}x{h}@{fps} 실패: {e}')
            try:
                pipe.stop()
            except RuntimeError:
                pass
            continue
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        return pipe, rs.align(rs.stream.color), intr.fx, prof.get_device().first_depth_sensor().get_depth_scale()
    raise RuntimeError('프레임이 오는 카메라 설정이 없어요')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--orient', required=True)
    ap.add_argument('--word', required=True, help='주문 글자 (색 이름), 예: YELLOW')
    ap.add_argument('--digit', default='', help='주문 숫자 1~3')
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--color', default='')
    ap.add_argument('--depth', default='')
    ap.add_argument('--fx', type=float, default=615.0)
    a = ap.parse_args()

    needed = Counter(a.word.upper() + a.digit)
    yolo, net = YOLO(a.model), load_model(os.path.expanduser(a.orient))
    print('주문:', dict(needed))

    if a.color:
        bgr, depth = cv2.imread(os.path.expanduser(a.color)), np.load(os.path.expanduser(a.depth))
        cands, why = analyse(bgr, depth, a.fx, yolo, net, a.conf, a.imgsz)
        if not cands:
            print(why)
            return
        pick = choose(cands, needed)
        dst = os.path.splitext(os.path.expanduser(a.color))[0] + '_pick.jpg'
        vis = draw(bgr, cands, needed, pick)
        for i, line in enumerate(report_ascii(cands, needed, pick)):
            cv2.putText(vis, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
            cv2.putText(vis, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        cv2.imwrite(dst, vis)
        print('\n'.join(report(cands, needed, pick)), '\n→', dst)
        return

    pipe, align, fx, scale = open_camera(PROFILES)
    save = os.path.expanduser('~/cube_dataset/grasp')
    os.makedirs(save, exist_ok=True)
    med, tracker = DepthMedian(5), FaceTracker()        # 깜빡임 줄이기: depth 5프레임 중앙값 + 면 상태 이력
    try:
        while True:
            fr = align.process(pipe.wait_for_frames())
            cf, df = fr.get_color_frame(), fr.get_depth_frame()
            if not cf or not df:
                continue
            bgr = np.asanyarray(cf.get_data())
            depth = np.asanyarray(df.get_data()).astype(np.float32) * scale
            depth = med.push(depth)
            cands, why = analyse(bgr, depth, fx, yolo, net, a.conf, a.imgsz, tracker)
            pick = choose(cands, needed) if cands else None
            vis = draw(bgr, cands, needed, pick)
            for i, line in enumerate(report_ascii(cands, needed, pick) if cands else [why]):
                cv2.putText(vis, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
                cv2.putText(vis, line, (8, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.imshow('pick check (s=save, q=quit)', vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('s'):
                ts = time.strftime('%H%M%S')
                cv2.imwrite(os.path.join(save, f'color_{ts}.png'), bgr)
                np.save(os.path.join(save, f'color_{ts}_depth.npy'), depth)
                with open(os.path.join(save, f'color_{ts}.fx'), 'w') as f:
                    f.write(f'{fx:.3f}\n')
                cv2.imwrite(os.path.join(save, f'pick_{ts}.jpg'), vis)
                print('saved', ts)
            elif k == ord('q'):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
