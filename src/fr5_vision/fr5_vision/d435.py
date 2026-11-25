"""D435 한 대를 여는 작은 도우미 (색 + 깊이, 깊이를 색에 맞춤). pyrealsense2 는 열 때만 불러온다.

USB 2.0 에서는 높은 해상도가 열려도 프레임이 안 오는 경우가 있어서, 실제로 프레임이 오는 첫 설정을 쓴다.
"""
import numpy as np

PROFILES = [(848, 480, 15), (640, 480, 30), (640, 480, 15), (848, 480, 30), (1280, 720, 15)]


class D435:
    def __init__(self, profiles=PROFILES, log=print):
        import pyrealsense2 as rs
        for w, h, fps in profiles:
            pipe, cfg = rs.pipeline(), rs.config()
            cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
            cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
            try:
                prof = pipe.start(cfg)
                pipe.wait_for_frames(3000)
            except RuntimeError as e:
                log(f'  {w}x{h}@{fps} 실패: {e}')
                try:
                    pipe.stop()
                except RuntimeError:
                    pass
                continue
            intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
            self.K = [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]]
            self.scale = prof.get_device().first_depth_sensor().get_depth_scale()
            self.align, self.pipe, self.size = rs.align(rs.stream.color), pipe, (w, h)
            log(f'카메라 {w}x{h}@{fps}, fx {intr.fx:.1f}')
            return
        raise RuntimeError('프레임이 오는 카메라 설정이 없어요 (다른 프로그램이 카메라를 쓰고 있지 않은지 확인)')

    def grab(self):
        """(bgr, depth[m]) 한 쌍."""
        fr = self.align.process(self.pipe.wait_for_frames())
        return (np.asanyarray(fr.get_color_frame().get_data()).copy(),
                np.asanyarray(fr.get_depth_frame().get_data()).astype(np.float32) * self.scale)

    def stop(self):
        self.pipe.stop()
