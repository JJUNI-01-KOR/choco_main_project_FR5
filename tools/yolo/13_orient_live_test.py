#!/usr/bin/env python3
"""
13_orient_live_test.py : D435 화면(또는 사진)에서 글자 큐브마다 "글자 위쪽" 방향을 화살표로 보기

YOLO-OBB 로 큐브를 찾고, 방향 분류 모델(orient.pt)로 글자 위쪽을 구해 그린다.
  초록 박스 + 글자 + 확신도 / 빨간 화살표 = 글자 위쪽 / 숫자 = 위쪽 사진 각도[deg]
  (사진 각도: 오른쪽 0°, 아래쪽 +90°, 위쪽 -90°)
확신도가 --min-conf 보다 낮으면 화살표를 주황색으로 그린다 (믿지 말 것).

실물 확인 순서: 큐브를 글자가 똑바로 읽히게 놓고 → 화살표가 위쪽인지 → 큐브를 90° 씩 돌려 가며
화살표가 같이 돌아가는지 본다. 6/9 비슷한 글자와 N, O 도 같이 확인.

키: s = 현재 화면 저장 (~/cube_dataset/orient/live/ 에 결과 live_*.jpg + 원본 box__live_*.jpg)   q = 종료
주의: ROS2 realsense 노드가 켜져 있으면 카메라를 못 연다.

사용법:
  python 13_orient_live_test.py --model best.pt --orient ~/cube_dataset/orient/orient_v2.pt
  python 13_orient_live_test.py --model best.pt --orient orient_v2.pt --image 사진.jpg   # 사진 한 장
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
from ultralytics import YOLO

from orient_common import CROP
from fr5_vision.letter_orient import crop_cube, load_model, predict_k, up_angle_deg

PROFILES = [(1280, 720, 30), (1280, 720, 15), (848, 480, 30), (848, 480, 15), (640, 480, 30), (640, 480, 15)]


def annotate(img, yolo, net, imgsz, conf, min_conf):
    vis = img.copy()
    res = yolo(img, imgsz=imgsz, conf=conf, verbose=False)[0]
    out = []
    if res.obb is None or not len(res.obb):
        return vis, out
    for (cx, cy, w, h, r), c, k, poly in zip(res.obb.xywhr.cpu().numpy(), res.obb.conf.cpu().numpy(),
                                             res.obb.cls.cpu().numpy().astype(int),
                                             res.obb.xyxyxyxy.cpu().numpy()):
        kk, pk = predict_k(net, crop_cube(img, (cx, cy, w, h, float(r)), size=CROP))
        theta = up_angle_deg(float(r), kk)
        color = (0, 0, 255) if pk >= min_conf else (0, 165, 255)
        cv2.polylines(vis, [poly.astype(int)], True, (0, 220, 0), 2)
        L = 0.5 * max(w, h)
        tip = (int(cx + L * math.cos(math.radians(theta))), int(cy + L * math.sin(math.radians(theta))))
        cv2.arrowedLine(vis, (int(cx), int(cy)), tip, color, 3, tipLength=0.3)
        cv2.putText(vis, f'{yolo.names[k]} {c:.2f} up{theta:.0f} p{pk:.2f}', (int(cx) - 60, int(cy) - int(0.7 * max(w, h))),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        out.append((yolo.names[k], float(c), theta, pk))
    return vis, out


def open_camera(profiles, exposure):
    """프레임이 실제로 오는 첫 설정을 쓴다. 열리기만 하고 프레임이 안 오는 설정(USB 2.0 에서 흔함)은 건너뛴다."""
    import pyrealsense2 as rs
    ctx = rs.context()
    if len(ctx.devices) == 0:
        raise RuntimeError('RealSense 카메라가 없어요. USB 연결과 ROS2 카메라 노드가 꺼져 있는지 확인하세요.')
    dev = ctx.devices[0]
    usb = dev.get_info(rs.camera_info.usb_type_descriptor)
    print(f'카메라: {dev.get_info(rs.camera_info.name)}  USB {usb}')
    if usb.startswith('2'):
        print('  ⚠ USB 2.0 → 낮은 해상도만 안정적이에요. 파란색(SS) USB 3 포트에 꽂으면 더 좋아요.')
        profiles = [p for p in profiles if p[0] <= 848] or profiles
    for w, h, fps in profiles:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        try:
            prof = pipe.start(cfg)
            pipe.wait_for_frames(3000)      # 첫 프레임이 오는지
        except RuntimeError as e:
            print(f'  {w}x{h}@{fps} 실패: {e}')
            try:
                pipe.stop()
            except RuntimeError:
                pass
            continue
        print(f'  사용 설정: {w}x{h}@{fps}')
        if exposure > 0:
            cs = prof.get_device().first_color_sensor()
            cs.set_option(rs.option.enable_auto_exposure, 0)
            cs.set_option(rs.option.exposure, exposure)
        return pipe
    raise RuntimeError('프레임이 오는 카메라 설정이 없어요. USB 를 다시 꽂거나 --width/--height/--fps 로 지정해 보세요.')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='YOLO-OBB 가중치(best.pt)')
    ap.add_argument('--orient', required=True, help='방향 분류 가중치(orient.pt)')
    ap.add_argument('--conf', type=float, default=0.5)
    ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--min-conf', type=float, default=0.9, help='이보다 방향 확신도가 낮으면 주황색')
    ap.add_argument('--exposure', type=int, default=0)
    ap.add_argument('--image', default='', help='카메라 대신 사진 한 장 (결과를 <사진>_orient.jpg 로 저장)')
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    ap.add_argument('--fps', type=int, default=0)
    a = ap.parse_args()

    yolo, net = YOLO(a.model), load_model(os.path.expanduser(a.orient))
    if a.image:
        vis, out = annotate(cv2.imread(a.image), yolo, net, a.imgsz, a.conf, a.min_conf)
        dst = os.path.splitext(a.image)[0] + '_orient.jpg'
        cv2.imwrite(dst, vis)
        print(f'{len(out)}개 → {dst}')
        for o in out:
            print('  %s conf %.2f 위쪽 %.0f° 방향확신 %.2f' % o)
        return

    profiles = [(a.width, a.height, a.fps or 30)] if a.width and a.height else PROFILES
    pipe = open_camera(profiles, a.exposure)
    save_dir = os.path.expanduser('~/cube_dataset/orient/live')
    os.makedirs(save_dir, exist_ok=True)
    t_prev = time.time()
    try:
        while True:
            cf = pipe.wait_for_frames().get_color_frame()
            if not cf:
                continue
            raw = np.asanyarray(cf.get_data())
            vis, out = annotate(raw, yolo, net, a.imgsz, a.conf, a.min_conf)
            fps = 1.0 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()
            cv2.putText(vis, f'det {len(out)}  fps {fps:.0f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (255, 255, 255), 2)
            cv2.imshow('orient live (s=save, q=quit)', vis)
            k = cv2.waitKey(1) & 0xFF
            if k == ord('s'):
                ts = time.strftime('%H%M%S')
                cv2.imwrite(os.path.join(save_dir, f'live_{ts}.jpg'), vis)
                cv2.imwrite(os.path.join(save_dir, f'box__live_{ts}.jpg'), raw)   # 원본 (재학습용, 08_live_test.py 와 같은 이름)
                print('saved', ts, [(o[0], round(o[2])) for o in out])
            elif k == ord('q'):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
