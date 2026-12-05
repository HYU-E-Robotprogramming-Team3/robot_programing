"""Frame sources. Each read() returns a Frame:
  color_bgr uint8 (H,W,3), depth float32 meters aligned to color (or None),
  timestamp seconds, gt_T_cam_obj (synthetic only, else None).
"""
import time
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Frame:
    color_bgr: np.ndarray
    depth: np.ndarray
    timestamp: float
    gt_T_cam_obj: np.ndarray = None


class RealSenseSource:
    def __init__(self, width=640, height=480, fps=30, serial=None):
        import pyrealsense2 as rs

        self.rs = rs
        self.pipe = rs.pipeline()
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipe.start(cfg)
        self.align = rs.align(rs.stream.color)
        self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.W, self.H = intr.width, intr.height
        self.K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], np.float64)
        self.dist = np.asarray(intr.coeffs, np.float64)
        # Short warm-up so auto exposure settles
        for _ in range(15):
            self.pipe.wait_for_frames()

    def read(self):
        fs = self.align.process(self.pipe.wait_for_frames())
        c, d = fs.get_color_frame(), fs.get_depth_frame()
        color = np.asanyarray(c.get_data()).copy()
        depth = np.asanyarray(d.get_data()).astype(np.float32) * self.depth_scale
        return Frame(color, depth, c.get_timestamp() / 1000.0)

    def close(self):
        self.pipe.stop()


class RosSource:
    """Color + aligned depth from ROS 2 topics (realsense2_camera driver), so the camera
    can be shared with marker_detection. Needs `source /opt/ros/humble/setup.bash` and the
    driver started with `align_depth.enable:=true`."""

    def __init__(self, color_topic="/camera/camera/color/image_raw",
                 depth_topic="/camera/camera/aligned_depth_to_color/image_raw",
                 info_topic="/camera/camera/color/camera_info", slop=0.02, timeout=10.0):
        import queue
        import threading

        try:
            import rclpy
            import message_filters
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import CameraInfo, Image
        except ImportError as e:
            raise RuntimeError("ROS 2 not found. Run: source /opt/ros/humble/setup.bash") from e

        self.rclpy = rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("object_gs_ros_source")
        self.frames = queue.Queue(maxsize=1)  # keep only the newest pair
        self.info = None
        info_evt = threading.Event()

        def on_info(msg):
            if self.info is None:
                self.info = msg
                info_evt.set()

        self.node.create_subscription(CameraInfo, info_topic, on_info, 10)
        subs = [message_filters.Subscriber(self.node, Image, t, qos_profile=qos_profile_sensor_data)
                for t in (color_topic, depth_topic)]
        self.sync = message_filters.ApproximateTimeSynchronizer(subs, queue_size=10, slop=slop)
        self.sync.registerCallback(self._on_pair)

        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.spin_thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.spin_thread.start()

        print(f"[ros] waiting for {info_topic} ...")
        if not info_evt.wait(timeout):
            self.close()
            raise RuntimeError(f"no CameraInfo on {info_topic}. Is realsense2_camera running "
                               "with align_depth.enable:=true?")
        self.W, self.H = self.info.width, self.info.height
        self.K = np.array(self.info.k, np.float64).reshape(3, 3)
        self.dist = np.asarray(self.info.d, np.float64) if len(self.info.d) else np.zeros(5)

    @staticmethod
    def _img(msg):
        enc = msg.encoding.lower()
        if enc in ("bgr8", "rgb8"):
            a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
            a = a.reshape(msg.height, msg.width, 3)
            return (a[..., ::-1] if enc == "rgb8" else a).copy()
        if enc in ("16uc1", "mono16"):  # millimeters (REP 118)
            a = np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.step // 2)[:, :msg.width]
            return a.astype(np.float32) * 0.001
        if enc == "32fc1":  # meters
            a = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
            return a.copy()
        raise ValueError(f"unsupported image encoding {msg.encoding}")

    def _on_pair(self, color_msg, depth_msg):
        import queue

        try:
            item = (self._img(color_msg), self._img(depth_msg),
                    color_msg.header.stamp.sec + color_msg.header.stamp.nanosec * 1e-9)
        except ValueError as e:
            self.node.get_logger().error(str(e), throttle_duration_sec=2.0)
            return
        try:
            self.frames.get_nowait()
        except queue.Empty:
            pass
        self.frames.put(item)

    def read(self):
        import queue

        while True:
            try:
                color, depth, t = self.frames.get(timeout=5.0)
                return Frame(color, depth, t)
            except queue.Empty:
                print("[ros] no synchronized color/depth frames for 5 s, still waiting ...", flush=True)

    def close(self):
        try:
            self.executor.shutdown()
            self.node.destroy_node()
            if self.rclpy.ok():
                self.rclpy.shutdown()
        except Exception:
            pass


class SyntheticSource:
    """A rendered test scene: textured wall + floor (background) and a textured box
    (object) that rotates in front of a fixed camera. Provides the ground-truth object
    pose plus a noisy 'marker' pose so the whole pipeline can be tested without
    hardware. World frame == camera frame."""

    def __init__(self, width=640, height=480, fps=30, pose_noise_mm=2.0, pose_noise_deg=1.0, seed=0):
        from gaussians import GaussianSet
        from renderer import Renderer

        self.W, self.H = width, height
        f = 0.9 * width
        self.K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], np.float64)
        self.dist = np.zeros(5)
        self.renderer = Renderer(self.K, width, height)
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self.noise_t = pose_noise_mm / 1000.0
        self.noise_r = np.radians(pose_noise_deg)
        self.t0 = None
        self.i = 0
        lr = {k: 0.0 for k in ("means", "log_scales", "quats", "opacity_logits", "color_logits")}

        # background: wall at z=1.2 and floor at y=0.25
        bg = GaussianSet("gt_bg", lr, max_gaussians=10**7)
        u, v = np.meshgrid(np.linspace(-0.9, 0.9, 260), np.linspace(-0.7, 0.25, 140))
        wall = np.stack([u, v, np.full_like(u, 1.2)], -1).reshape(-1, 3)
        u, w = np.meshgrid(np.linspace(-0.9, 0.9, 260), np.linspace(0.3, 1.2, 130))
        floor = np.stack([u, np.full_like(u, 0.25), w], -1).reshape(-1, 3)
        pts = np.concatenate([wall, floor])
        chk = ((np.floor(pts[:, 0] / 0.15) + np.floor((pts[:, 1] + pts[:, 2]) / 0.15)) % 2)[:, None]
        cols = np.where(chk > 0, [0.85, 0.8, 0.7], [0.3, 0.35, 0.45]) + 0.1 * np.sin(pts * 20)
        bg.add_points(torch.tensor(pts, device="cuda").float(),
                      torch.tensor(np.clip(cols, 0, 1), device="cuda").float(),
                      min_scale=0.004, max_scale=0.006, opacity=0.99)

        # object: 12 x 8 x 10 cm box with a different colour + stripes per face
        obj = GaussianSet("gt_obj", lr, max_gaussians=10**7)
        hx, hy, hz = 0.06, 0.04, 0.05
        face_cols = [[0.9, 0.2, 0.2], [0.2, 0.8, 0.3], [0.2, 0.3, 0.9],
                     [0.9, 0.8, 0.2], [0.8, 0.3, 0.8], [0.2, 0.8, 0.8]]
        P, C = [], []
        n = 40
        a, b = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
        a, b = a.ravel(), b.ravel()
        for k, (axis, sgn) in enumerate([(0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)]):
            p = np.zeros((a.size, 3))
            half = np.array([hx, hy, hz])
            others = [i for i in range(3) if i != axis]
            p[:, axis] = sgn * half[axis]
            p[:, others[0]] = a * half[others[0]]
            p[:, others[1]] = b * half[others[1]]
            stripe = (np.floor((a + 1) * 4) % 2)[:, None]
            c = np.array(face_cols[k])[None] * (0.6 + 0.4 * stripe)
            P.append(p)
            C.append(c)
        obj.add_points(torch.tensor(np.concatenate(P), device="cuda").float(),
                       torch.tensor(np.concatenate(C), device="cuda").float(),
                       min_scale=0.0015, max_scale=0.002, opacity=0.99)
        self.gt_bg, self.gt_obj = bg, obj

    def gt_T_world_obj(self, t):
        from geometry import np_T, rot_x, rot_y

        return np_T(rot_y(0.6 * t) @ rot_x(0.35 * np.sin(0.4 * t)),
                    [0.03 * np.sin(0.3 * t), 0.02, 0.6])

    @torch.no_grad()
    def render_gt(self, T_world_obj):
        T = torch.tensor(T_world_obj, dtype=torch.float32, device="cuda")
        out = self.renderer.render(torch.eye(4, device="cuda"), [(self.gt_bg, None), (self.gt_obj, T)])
        rgb = (out["rgb"].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        depth = out["depth"].cpu().numpy().astype(np.float32)
        depth[out["alpha"].cpu().numpy() < 0.5] = 0.0
        return rgb[..., ::-1].copy(), depth

    def read(self):
        if self.t0 is None:
            self.t0 = time.time()
        t = self.i / self.fps
        self.i += 1
        wait = self.t0 + t - time.time()
        if wait > 0:
            time.sleep(wait)
        T = self.gt_T_world_obj(t)
        color, depth = self.render_gt(T)
        return Frame(color, depth, t, gt_T_cam_obj=T)

    def noisy(self, T):
        from geometry import np_T, rot_x, rot_y, rot_z

        r = self.rng.normal(0, self.noise_r, 3)
        dR = rot_x(r[0]) @ rot_y(r[1]) @ rot_z(r[2])
        return np_T(T[:3, :3] @ dR, T[:3, 3] + self.rng.normal(0, self.noise_t, 3))

    def close(self):
        pass
