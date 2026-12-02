#!/usr/bin/env python3
"""
14_grasp_view.py : 잡기 판정(grasp_checker)이 실제 D435 depth 에서 맞는지 눈으로 확인하기

YOLO-OBB 로 큐브를 찾고, 큐브마다 손가락이 들어갈 자리 4곳(0+, 0-, 90+, 90-)을 화면에 그린다.
  초록 = 비어 있음(잡을 수 있음), 빨강 = 막힘 (이웃 큐브·벽·depth 없음)
  큐브 옆 글씨: 글자, 열린 축 (0 = 큐브 x 방향으로 닫힘, 90 = y 방향), 막힘 이유가 있는 면의 숫자
  빨간 화살표 = 글자 위쪽 (--orient 를 줬을 때)
확인 방법: 큐브를 일부러 붙여 놓거나 벽에 붙이고, 막힌 면이 빨갛게 나오는지 본다.
  틀리면 s 로 저장해 두고 알려준다 (색 사진 + depth).

바닥은 큐브 주변에서 평면으로 맞춘다 (스캔 자세가 기울어 있어서). 화면 아래에 맞춘 평면의
기울기(가운데와 가장자리의 바닥 깊이 차이 mm)를 보여 준다.

키: s = 저장 (~/cube_dataset/grasp/ 에 color/depth/결과)   q = 종료
주의: ROS2 realsense 노드가 켜져 있으면 카메라를 못 연다.

사용법:
  python 14_grasp_view.py --model best.pt
  python 14_grasp_view.py --model best.pt --orient ~/cube_dataset/orient/orient_v2.pt
  python 14_grasp_view.py --model best.pt --color color_HHMMSS.png --depth color_HHMMSS_depth.npy --fx $(cat color_HHMMSS.fx)   # 저장한 장면 다시 보기
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

from orient_common import CROP
from smooth import DepthMedian, FaceTracker, dedup
from fr5_vision.grasp_checker import (FACE_NAMES, check_cube, fit_floor, region_polygons,
                                      roi_mask_from_cubes)
from fr5_vision.letter_orient import crop_cube, load_model, predict_k, up_angle_deg

PROFILES = [(848, 480, 15), (640, 480, 30), (640, 480, 15), (848, 480, 30), (1280, 720, 15)]


def annotate(bgr, depth_m, fx, yolo, net, conf, imgsz, tracker=None):
    vis = bgr.copy()
    res = yolo(bgr, imgsz=imgsz, conf=conf, verbose=False)[0]
    cubes = []
    if res.obb is not None and len(res.obb):
        for (cx, cy, w, h, r), c, k in zip(res.obb.xywhr.cpu().numpy(), res.obb.conf.cpu().numpy(),
                                           res.obb.cls.cpu().numpy().astype(int)):
            cubes.append(((float(cx), float(cy), float(w), float(h), float(r)), yolo.names[k], float(c)))
    cubes = [(xywhr, name) for xywhr, name, _ in dedup(cubes)]      # 같은 자리에 겹친 검출은 하나만
    if not cubes:
        return vis, [], 'no cube'
    try:
        floor = fit_floor(depth_m, roi_mask_from_cubes(depth_m.shape, [c[0] for c in cubes]))
    except ValueError as e:
        return vis, [], f'floor fit failed: {e}'
    tilt_mm = (floor.at(depth_m.shape[1] - 1, depth_m.shape[0] / 2) - floor.at(0, depth_m.shape[0] / 2)) * 1000.0
    pp = (depth_m.shape[1] / 2.0, depth_m.shape[0] / 2.0)
    overlay = vis.copy()
    out = []
    if tracker is not None:
        tracker.begin()
    for xywhr, name in cubes:
        res_c = check_cube(depth_m, floor, xywhr, fx)
        blocked = tracker.stable(xywhr[0], xywhr[1], res_c.faces) if tracker is not None else res_c.blocked
        for face, poly in enumerate(region_polygons(floor, xywhr, fx, principal=pp)):
            color = (0, 0, 255) if blocked[face] else (0, 200, 0)
            cv2.fillConvexPoly(overlay, np.round(poly).astype(np.int32), color)
        cx, cy = int(xywhr[0]), int(xywhr[1])
        ok0, ok90 = not (blocked[0] or blocked[1]), not (blocked[2] or blocked[3])
        axes = ('0' if ok0 else '-') + ('90' if ok90 else '-')
        bad = ','.join(FACE_NAMES[i] for i, b in enumerate(blocked) if b)
        cv2.putText(vis, f'{name} open[{axes}]' + (f' X:{bad}' if bad else ''), (cx - 50, cy - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3)
        cv2.putText(vis, f'{name} open[{axes}]' + (f' X:{bad}' if bad else ''), (cx - 50, cy - 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        if net is not None:
            kk, pk = predict_k(net, crop_cube(bgr, xywhr, size=CROP))
            theta = up_angle_deg(xywhr[4], kk)
            tip = (int(cx + 0.6 * xywhr[2] * math.cos(math.radians(theta))),
                   int(cy + 0.6 * xywhr[2] * math.sin(math.radians(theta))))
            cv2.arrowedLine(vis, (cx, cy), tip, (255, 0, 0), 2, tipLength=0.3)
        out.append((name, res_c))
    if tracker is not None:
        tracker.end()
    vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
    return vis, out, f'floor tilt across image {tilt_mm:+.1f} mm'


def open_camera(profiles):
    import pyrealsense2 as rs
    if len(rs.context().devices) == 0:
        raise RuntimeError('RealSense 카메라가 없어요. USB 연결과 ROS2 카메라 노드가 꺼져 있는지 확인하세요.')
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
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        print(f'  사용 설정: {w}x{h}@{fps}, fx {intr.fx:.1f}')
        return pipe, rs.align(rs.stream.color), intr.fx, scale
    raise RuntimeError('프레임이 오는 카메라 설정이 없어요 (USB 3 포트에 꽂아 보세요)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='YOLO-OBB 가중치')
    ap.add_argument('--orient', default='', help='방향 분류 가중치 (주면 글자 위쪽 화살표도 그림)')
    ap.add_argument('--conf', type=float, default=0.4)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--color', default='', help='저장한 색 사진 (카메라 대신)')
    ap.add_argument('--depth', default='', help='저장한 depth [m] .npy')
    ap.add_argument('--fx', type=float, default=0.0, help='저장한 장면의 초점거리[px]')
    a = ap.parse_args()

    yolo = YOLO(a.model)
    net = load_model(os.path.expanduser(a.orient)) if a.orient else None

    if a.color:
        bgr, depth = cv2.imread(a.color), np.load(a.depth)
        vis, out, info = annotate(bgr, depth, a.fx, yolo, net, a.conf, a.imgsz)
        dst = os.path.splitext(a.color)[0] + '_grasp.jpg'
        cv2.imwrite(dst, vis)
        print(info, '→', dst)
        for name, r in out:
            print(f'  {name}: 열린 축 0={r.grip_ok_0} 90={r.grip_ok_90}  막힘 {r.blocked}')
        return

    pipe, align, fx, scale = open_camera(PROFILES)
    save_dir = os.path.expanduser('~/cube_dataset/grasp')
    os.makedirs(save_dir, exist_ok=True)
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
            vis, out, info = annotate(bgr, depth, fx, yolo, net, a.conf, a.imgsz, tracker)
            cv2.putText(vis, f'{len(out)} cubes  {info}', (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 2)
            cv2.imshow('grasp view (s=save, q=quit)', vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('s'):
                ts = time.strftime('%H%M%S')
                cv2.imwrite(os.path.join(save_dir, f'color_{ts}.png'), bgr)
                np.save(os.path.join(save_dir, f'color_{ts}_depth.npy'), depth)
                cv2.imwrite(os.path.join(save_dir, f'view_{ts}.jpg'), vis)
                with open(os.path.join(save_dir, f'color_{ts}.fx'), 'w') as f:
                    f.write(f'{fx:.3f}\n')                  # 다시 볼 때 --fx 로 쓴다
                print('saved', ts, f'(fx {fx:.1f})')
            elif k == ord('q'):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
