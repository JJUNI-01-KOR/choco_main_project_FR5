#!/usr/bin/env python3
"""
08_live_test.py : D435로 실시간 큐브 인식 테스트

화면 표시:
  초록 박스 + 글자 + 신뢰도 + 잡기 각도(g, 0~90°) + 카메라까지 거리(z, m)
  --target "AC2" 를 주면 해당 글자만 굵은 노란 박스, 찾은 순서대로 번호 표시

카메라 설정:
  1280x720@30 → 1280x720@15 → 848x480@30 → 640x480@30 → 640x480@15 순서로 시도해서
  처음 열리는 설정을 씀 (USB 2.0 연결이면 높은 설정이 안 열림)
  --width/--height/--fps 를 주면 그 설정만 시도

키:
  s = 현재 화면 저장 (~/cube_dataset/live/ 에 원본 + 결과)   ← 틀린 장면을 모아 추가 학습용
  q = 종료

주의:
  ROS2 realsense 노드가 켜져 있으면 카메라를 못 열어요. 먼저 끄고 실행하세요.

사용법:
  python 08_live_test.py --model runs/obb/cube_final-2/weights/best.pt
  python 08_live_test.py --model runs/obb/cube_final-2/weights/best.pt --target ACE
  python 08_live_test.py --model runs/obb/cube_final-2/weights/best.pt --width 640 --height 480 --fps 30
"""
import argparse
import math
import os
import time

import cv2
import numpy as np
import pyrealsense2 as rs
from ultralytics import YOLO

PROFILES = [(1280, 720, 30), (1280, 720, 15), (848, 480, 30), (640, 480, 30), (640, 480, 15)]


def open_camera(profiles, exposure):
    ctx = rs.context()
    if len(ctx.devices) == 0:
        raise RuntimeError("RealSense 카메라가 없어요. USB 연결과 ROS2 카메라 노드가 꺼져 있는지 확인하세요.")
    dev = ctx.devices[0]
    usb = dev.get_info(rs.camera_info.usb_type_descriptor) if dev.supports(rs.camera_info.usb_type_descriptor) else "?"
    print(f"카메라: {dev.get_info(rs.camera_info.name)}  USB {usb}")
    if usb.startswith("2"):
        print("  ⚠ USB 2.0으로 연결됨 → 해상도/fps가 제한돼요. USB 3 포트(파란색, SS)에 꽂는 걸 추천해요.")

    last_err = None
    for w, h, fps in profiles:
        pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        try:
            prof = pipe.start(cfg)
        except RuntimeError as e:
            print(f"  {w}x{h}@{fps} 실패: {e}")
            last_err = e
            continue
        print(f"  사용 설정: {w}x{h}@{fps}")
        if exposure > 0:
            cs = prof.get_device().first_color_sensor()
            cs.set_option(rs.option.enable_auto_exposure, 0)
            cs.set_option(rs.option.exposure, exposure)
        return pipe, w, h
    raise RuntimeError(f"열 수 있는 카메라 설정이 없어요: {last_err}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--target", default="", help="찾을 글자 순서, 예: AC2")
    ap.add_argument("--exposure", type=int, default=0, help="0이면 자동 노출, 값을 주면 고정")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--height", type=int, default=0)
    ap.add_argument("--fps", type=int, default=0)
    a = ap.parse_args()

    profiles = [(a.width, a.height, a.fps or 30)] if a.width and a.height else PROFILES

    model = YOLO(a.model)
    names = model.names
    target = [c for c in a.target.upper() if not c.isspace()]

    pipe, W, H = open_camera(profiles, a.exposure)
    align = rs.align(rs.stream.color)

    save_dir = os.path.expanduser("~/cube_dataset/live")
    os.makedirs(save_dir, exist_ok=True)
    t_prev = time.time()

    try:
        while True:
            fr = align.process(pipe.wait_for_frames())
            cf, df = fr.get_color_frame(), fr.get_depth_frame()
            if not cf or not df:
                continue
            img = np.asanyarray(cf.get_data())
            res = model(img, imgsz=a.imgsz, conf=a.conf, verbose=False)[0]
            vis = img.copy()

            dets = []
            if res.obb is not None and len(res.obb):
                for (cx, cy, w, h, r), c, k, poly in zip(
                        res.obb.xywhr.cpu().numpy(), res.obb.conf.cpu().numpy(),
                        res.obb.cls.cpu().numpy().astype(int), res.obb.xyxyxyxy.cpu().numpy()):
                    zs = [df.get_distance(min(max(int(cx) + du, 0), W - 1), min(max(int(cy) + dv, 0), H - 1))
                          for du in range(-3, 4) for dv in range(-3, 4)]
                    zs = [z for z in zs if z > 0]
                    z = float(np.median(zs)) if zs else 0.0
                    dets.append(dict(name=names[k], conf=float(c), cx=cx, cy=cy,
                                     grasp=math.degrees(r) % 90, z=z, poly=poly.astype(int)))

            # 목표 글자 순서대로 하나씩 배정 (같은 글자가 여러 개면 신뢰도 높은 것부터)
            used, order = set(), {}
            for i, t in enumerate(target):
                cand = [j for j, d in enumerate(dets) if d["name"] == t and j not in used]
                if cand:
                    j = max(cand, key=lambda j: dets[j]["conf"])
                    used.add(j)
                    order[j] = i + 1

            for j, d in enumerate(dets):
                hit = j in order
                cv2.polylines(vis, [d["poly"]], True, (0, 255, 255) if hit else (0, 220, 0), 4 if hit else 2)
                label = f"{d['name']} {d['conf']:.2f} g{d['grasp']:.0f} z{d['z']:.3f}"
                if hit:
                    label = f"#{order[j]} " + label
                cv2.putText(vis, label, (int(d["cx"]) - 60, int(d["cy"]) - 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            missing = [t for i, t in enumerate(target) if (i + 1) not in order.values()]
            fps = 1.0 / max(time.time() - t_prev, 1e-6)
            t_prev = time.time()
            info = f"{W}x{H}  det {len(dets)}  fps {fps:.0f}"
            if target:
                info += f"  target {''.join(target)}  missing {''.join(missing) or '-'}"
            cv2.putText(vis, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.imshow("cube live (s=save, q=quit)", vis)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("s"):
                ts = time.strftime("%H%M%S")
                cv2.imwrite(os.path.join(save_dir, f"box__live_{ts}.jpg"), img)
                cv2.imwrite(os.path.join(save_dir, f"result_{ts}.jpg"), vis)
                print("saved", ts, [(d["name"], round(d["conf"], 2)) for d in dets])
            elif k == ord("q"):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
