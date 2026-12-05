"""Real-time 3DGS + ArUco marker. Two modes (config.yaml `mode`):

  track       : the scene (background) is reconstructed with 3DGS and the live marker
                pose is shown inside the 3D scene (digital twin). Poses -> CSV.
  reconstruct : the object carrying the marker is reconstructed as its own Gaussians.

  python main.py --source realsense          # real camera (fixed camera)
  python main.py --source synthetic          # no hardware: rendered test scene
  python main.py --source synthetic --headless --duration 60   # self-test with metrics

Keys in the viewer: q quit | s save PLY | k toggle keyframe capture | o toggle orbit
"""
import argparse
import collections
import os
import sys
import time

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from aruco_tracker import MarkerTracker, draw_overlay  # noqa: E402
from camera_pose import StaticCameraPose  # noqa: E402
from geometry import look_at, np_inv_T, rotation_angle_deg  # noqa: E402
from mapper import MapperProcess  # noqa: E402
from renderer import Renderer  # noqa: E402


class KeyframeSelector:
    def __init__(self, cfg):
        self.rot_deg = cfg["kf_rot_deg"]
        self.trans_m = cfg["kf_trans_m"]
        self.min_dt = cfg["kf_min_interval_s"]
        self.last = None  # (T_cam_obj, T_world_cam, t)

    def __call__(self, T_world_cam, T_world_obj, t):
        """T_world_obj may be None (marker not visible): decide on camera motion only."""
        T_cam_obj = None if T_world_obj is None else np_inv_T(T_world_cam) @ T_world_obj
        if self.last is None:
            self.last = (T_cam_obj, T_world_cam, t)
            return True
        Tco, Twc, tl = self.last
        if t - tl < self.min_dt:
            return False
        if Tco is not None and T_cam_obj is not None:
            d_obj_rot = rotation_angle_deg(Tco[:3, :3].T @ T_cam_obj[:3, :3])  # new face visible?
            d_obj_t = np.linalg.norm(Tco[:3, 3] - T_cam_obj[:3, 3])
        else:
            d_obj_rot = d_obj_t = 0.0
        d_cam_rot = rotation_angle_deg(Twc[:3, :3].T @ T_world_cam[:3, :3])
        d_cam_t = np.linalg.norm(Twc[:3, 3] - T_world_cam[:3, 3])
        if max(d_obj_rot, d_cam_rot) > self.rot_deg or max(d_obj_t, d_cam_t) > self.trans_m:
            self.last = (T_cam_obj, T_world_cam, t)
            return True
        return False


def make_camera_pose(cfg):
    """Phase 1: fixed camera. Phase 2: set `robot.reader` (module:Class implementing
    camera_pose.RobotStateReader) and `robot.T_ee_cam_json` (from tools/handeye.py)."""
    rc = cfg.get("robot") or {}
    if not rc.get("reader"):
        return StaticCameraPose(cfg.get("T_world_cam"))
    import importlib
    import json

    from camera_pose import RobotCameraPose

    mod, cls = rc["reader"].split(":")
    reader = getattr(importlib.import_module(mod), cls)(**rc.get("reader_args", {}))
    if rc.get("T_ee_cam_json") == "arm_model":  # camera mount from twolink_kinematics ArmGeometry
        from ros_robot import arm_T_ee_cam

        T_ee_cam = arm_T_ee_cam(reader.geometry)
    else:
        with open(rc["T_ee_cam_json"]) as f:
            T_ee_cam = np.array(json.load(f)["T_ee_cam"])
    print(f"[camera] robot pose from {rc['reader']} (camera moves with the arm)")
    return RobotCameraPose(reader, T_ee_cam, anchor_first=rc.get("anchor_first", True))


def skin_mask(bgr):
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    m = cv2.inRange(ycc, (0, 135, 85), (255, 180, 135))
    return cv2.dilate(m, np.ones((9, 9), np.uint8)) > 0


def build_loss_mask(frame, info, cfg):
    h, w = frame.color_bgr.shape[:2]
    keep = np.ones((h, w), bool)
    if cfg["mask_markers"] and info is not None:
        mm = np.zeros((h, w), np.uint8)
        for c in info.get("marker_mask_corners", []):
            cv2.fillConvexPoly(mm, c.astype(np.int32), 1)
        mm = cv2.dilate(mm, np.ones((7, 7), np.uint8))
        keep &= mm == 0
    if cfg["mask_skin"]:
        keep &= ~skin_mask(frame.color_bgr)
    return keep


def to_bgr(rgb_t):
    img = (rgb_t.detach().clamp(0, 1).permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)
    return np.ascontiguousarray(img)  # OpenCV drawing needs contiguous memory


def depth_vis(d, dmax=1.5):
    v = (np.clip(d / dmax, 0, 1) * 255).astype(np.uint8)
    out = cv2.applyColorMap(255 - v, cv2.COLORMAP_TURBO)
    out[d <= 0] = 0  # no depth -> black
    return out


def label(img, text):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(img, (0, 0), (w + 14, h + 14), (0, 0, 0), -1)
    cv2.putText(img, text, (7, h + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


@torch.no_grad()
def render_views(r, snap, T_world_cam, T_world_obj, orbit_angle, obj_center_dist):
    dev = "cuda"
    Twc = torch.tensor(T_world_cam, dtype=torch.float32, device=dev)
    Two = torch.tensor(T_world_obj, dtype=torch.float32, device=dev)
    live = r.render(Twc, [(snap["bg"], None), (snap["obj"], Two)])
    # orbit around the object (object only, in object frame)
    eye = [obj_center_dist * np.sin(orbit_angle), -0.5 * obj_center_dist, -obj_center_dist * np.cos(orbit_angle)]
    Tc = torch.tensor(look_at(eye, [0, 0, 0]), dtype=torch.float32, device=dev)
    orbit = r.render(Tc, [(snap["obj"], None)])
    return to_bgr(live["rgb"]), live["depth"].cpu().numpy() * (live["alpha"].cpu().numpy() > 0.5), to_bgr(orbit["rgb"])


# ----------------------------------------------------------------------------- track-mode views
def _project(K, T_view_world, pts_world):
    """world points (N,3) -> pixels (N,2), mask of points in front of the camera."""
    p = pts_world @ T_view_world[:3, :3].T + T_view_world[:3, 3]
    front = p[:, 2] > 0.02
    uv = (p @ K.T)
    uv = uv[:, :2] / np.maximum(uv[:, 2:], 1e-6)
    return uv, front


def draw_marker_3d(img, K, T_world_view, T_world_marker, size, trail=None, color=(0, 255, 255)):
    """Axes + square outline of the marker and its trail, seen from a (virtual) camera."""
    T_view_world = np_inv_T(T_world_view)
    if trail is not None and len(trail) > 1:
        uv, front = _project(K, T_view_world, np.asarray(trail))
        for a, b, fa, fb in zip(uv[:-1], uv[1:], front[:-1], front[1:]):
            if fa and fb:
                cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 160, 0), 2, cv2.LINE_AA)
    if T_world_marker is None:
        return img
    h = size / 2
    sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
    sq_w = sq @ T_world_marker[:3, :3].T + T_world_marker[:3, 3]
    uv, front = _project(K, T_view_world, sq_w)
    if front.all():
        cv2.polylines(img, [uv.astype(np.int32)], True, color, 2, cv2.LINE_AA)
    T_view_marker = T_view_world @ T_world_marker
    if T_view_marker[2, 3] > 0.02:
        rvec, _ = cv2.Rodrigues(T_view_marker[:3, :3])
        cv2.drawFrameAxes(img, K, np.zeros(5), rvec, T_view_marker[:3, 3], size * 1.2, 3)
    return img


def draw_camera_3d(img, K, T_world_view, T_world_cam, K_cam, W, H, depth=0.08):
    """Small frustum of the real camera, seen from a virtual camera."""
    corners = np.array([[0, 0], [W, 0], [W, H], [0, H]], float)
    rays = np.c_[(corners[:, 0] - K_cam[0, 2]) / K_cam[0, 0], (corners[:, 1] - K_cam[1, 2]) / K_cam[1, 1], np.ones(4)]
    pts_cam = np.vstack([[0, 0, 0], rays * depth])
    pts_w = pts_cam @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
    uv, front = _project(K, np_inv_T(T_world_view), pts_w)
    if front.all():
        uv = uv.astype(np.int32)
        for i in range(1, 5):
            cv2.line(img, tuple(uv[0]), tuple(uv[i]), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.polylines(img, [uv[1:]], True, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def euler_zyx_deg(R):
    """roll(x), pitch(y), yaw(z) in degrees for R = Rz(yaw) Ry(pitch) Rx(roll)."""
    pitch = np.degrees(np.arcsin(-np.clip(R[2, 0], -1, 1)))
    roll = np.degrees(np.arctan2(R[2, 1], R[2, 2]))
    yaw = np.degrees(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


def pose_text(T):
    r, p, y = euler_zyx_deg(T[:3, :3])
    x, yy, z = T[:3, 3] * 100
    return f"x {x:+6.1f}  y {yy:+6.1f}  z {z:+6.1f} cm   roll {r:+6.1f}  pitch {p:+6.1f}  yaw {y:+6.1f}"


def put_bottom(img, text):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    H = img.shape[0]
    cv2.rectangle(img, (0, H - h - 14), (w + 14, H), (0, 0, 0), -1)
    cv2.putText(img, text, (7, H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return img


@torch.no_grad()
def render_track_views(r, snap, K, T_world_cam, T_world_marker, trail, pivot, orbit_angle, marker_size, src):
    def bg_render(T):
        out = r.render(torch.tensor(T, dtype=torch.float32), [(snap["bg"], None)])
        return to_bgr(out["rgb"])

    live = bg_render(T_world_cam)
    draw_marker_3d(live, K, T_world_cam, T_world_marker, marker_size, trail)
    # orbit: swing around the pivot, starting from the real camera position
    off = T_world_cam[:3, 3] - pivot
    c, s_ = np.cos(orbit_angle), np.sin(orbit_angle)
    Ry = np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])
    eye = pivot + Ry @ off + np.array([0, -0.25 * np.linalg.norm(off), 0])
    T_orbit = look_at(eye, pivot)
    orbit = bg_render(T_orbit)
    draw_camera_3d(orbit, K, T_orbit, T_world_cam, src.K, src.W, src.H)
    draw_marker_3d(orbit, K, T_orbit, T_world_marker, marker_size, trail)
    # top view: look down on the pivot; image up = away from the real camera
    d = max(np.linalg.norm(off), 0.3)
    T_top = look_at(pivot + np.array([0, -1.2 * d, 0.0]), pivot, up=(0, 0, 1))
    top = bg_render(T_top)
    draw_camera_3d(top, K, T_top, T_world_cam, src.K, src.W, src.H)
    draw_marker_3d(top, K, T_top, T_world_marker, marker_size, trail)
    return live, orbit, top


def draw_path(img, K, T_world_view, pts, color=(0, 220, 0)):
    if len(pts) < 2:
        return img
    uv, front = _project(K, np_inv_T(T_world_view), np.asarray(pts))
    for a, b, fa, fb in zip(uv[:-1], uv[1:], front[:-1], front[1:]):
        if fa and fb:
            cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), color, 2, cv2.LINE_AA)
    return img


def draw_point(img, K, T_world_view, p, color=(0, 0, 255)):
    uv, front = _project(K, np_inv_T(T_world_view), np.asarray([p]))
    if front[0]:
        cv2.circle(img, tuple(int(v) for v in uv[0]), 6, color, -1, cv2.LINE_AA)
    return img


@torch.no_grad()
def render_map_views(r, snap, K, T_world_cam, T_world_marker, trail, cam_trail, base, orbit_angle,
                     marker_size, src, vcfg):
    """Camera on the arm: current view + whole-map views centred on the robot base.
    World frame = first camera pose (y down, z = initial viewing direction)."""
    def bg_render(T):
        out = r.render(torch.tensor(T, dtype=torch.float32), [(snap["bg"], None)])
        return to_bgr(out["rgb"])

    live = bg_render(T_world_cam)
    draw_marker_3d(live, K, T_world_cam, T_world_marker, marker_size, trail)

    def decorate(img, T_view):
        draw_path(img, K, T_view, cam_trail)
        draw_point(img, K, T_view, base)
        draw_camera_3d(img, K, T_view, T_world_cam, src.K, src.W, src.H, depth=0.12)
        draw_marker_3d(img, K, T_view, T_world_marker, marker_size, trail)
        return img

    # orbit: circle around the base, looking slightly down at it
    R, E = vcfg.get("map_orbit_radius", 1.2), vcfg.get("map_orbit_height", 0.6)
    eye = base + np.array([R * np.sin(orbit_angle), -E, -R * np.cos(orbit_angle)])
    T_orbit = look_at(eye, base)
    orbit = decorate(bg_render(T_orbit), T_orbit)
    # top view: straight down onto the base; image up = the direction the camera faced at start
    T_top = look_at(base + np.array([0.0, -vcfg.get("map_top_height", 2.5), 0.0]), base, up=(0, 0, 1))
    top = decorate(bg_render(T_top), T_top)
    return live, orbit, top


def evaluate_track(src, snap, r, out_dir, n=8):
    """Track mode on the synthetic scene: background-only render vs. ground-truth
    background without the moving object (ghosts of the object lower the PSNR)."""
    vals = []
    with torch.no_grad():
        far = np.eye(4)
        far[2, 3] = -50.0  # move the GT object out of view
        gt_bgr, _ = src.render_gt(far)
        out = r.render(torch.eye(4), [(snap["bg"], None)])
        pred = to_bgr(out["rgb"])
        mse = ((pred.astype(np.float32) - gt_bgr.astype(np.float32)) ** 2).mean()
        vals.append(10 * np.log10(255**2 / mse))
        cv2.imwrite(os.path.join(out_dir, "eval_bg_vs_gt.png"), np.hstack([pred, gt_bgr]))
    return float(np.mean(vals))


def evaluate_synthetic(src, snap, r, out_dir, n=12):
    """PSNR of the reconstruction on unseen object poses (synthetic source only)."""
    psnr_full, psnr_obj = [], []
    with torch.no_grad():
        for k in range(n):
            t = 1000.0 + 7.3 * k  # poses never used for training
            T = src.gt_T_world_obj(t)
            gt_bgr, gt_depth = src.render_gt(T)
            out = r.render(torch.eye(4, device="cuda"),
                         [(snap["bg"], None), (snap["obj"], T)])
            pred = to_bgr(out["rgb"]).astype(np.float32)
            gt = gt_bgr.astype(np.float32)
            obj_px = (gt_depth > 0) & (gt_depth < 0.75)
            obj_px &= np.abs(np.arange(gt.shape[0])[:, None] - 259) < 140  # exclude the near floor
            mse = ((pred - gt) ** 2).mean()
            mse_o = ((pred - gt) ** 2)[obj_px].mean()
            psnr_full.append(10 * np.log10(255**2 / mse))
            psnr_obj.append(10 * np.log10(255**2 / mse_o))
            if k == 0:
                cv2.imwrite(os.path.join(out_dir, "eval_pred_vs_gt.png"), np.hstack([pred.astype(np.uint8), gt_bgr]))
    return float(np.mean(psnr_full)), float(np.mean(psnr_obj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    ap.add_argument("--source", choices=["ros", "realsense", "synthetic"], default="ros",
                    help="ros: subscribe to realsense2_camera topics (camera shared with the robot), "
                         "realsense: open the camera directly, synthetic: no hardware")
    ap.add_argument("--fixed-camera", action="store_true",
                    help="ignore robot_state and treat the camera as fixed (ros source only)")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (0 = run until q)")
    ap.add_argument("--out", default="output")
    args = ap.parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    os.makedirs(args.out, exist_ok=True)
    track = cfg.get("mode", "track") == "track"
    cfg["mapping"]["reconstruct_object"] = not track
    if track:  # the box around the marker is "moving stuff", masked out of the background
        cfg["mapping"]["object_bbox_min"] = cfg["track"]["mask_box_min"]
        cfg["mapping"]["object_bbox_max"] = cfg["track"]["mask_box_max"]
    print(f"[mode] {'track (3DGS background + live marker)' if track else 'reconstruct (object Gaussians)'}")

    if args.source == "ros":
        from sources import RosSource

        src = RosSource(**cfg.get("ros", {}))
    elif args.source == "realsense":
        from sources import RealSenseSource

        src = RealSenseSource(**cfg["camera"])
    else:
        from sources import SyntheticSource

        syn = dict(cfg["synthetic"])
        # synthetic object frame = box centre, so use a symmetric box
        cfg["mapping"]["object_bbox_min"] = syn.pop("object_bbox_min", [-0.1, -0.1, -0.1])
        cfg["mapping"]["object_bbox_max"] = syn.pop("object_bbox_max", [0.1, 0.1, 0.1])
        cfg["aruco"]["marker_size"] = 0.1  # draw the synthetic box frame at a visible size
        cfg["masking"]["mask_skin"] = False  # the synthetic wall has skin-like colours
        src = SyntheticSource(**syn)
    print(f"[source] {args.source} {src.W}x{src.H} fx={src.K[0, 0]:.1f}")

    tracker = MarkerTracker(cfg["aruco"], src.K, src.dist)
    if args.source != "ros" or args.fixed_camera:  # no robot_state without ROS
        cfg["robot"] = {}
    cam_pose = make_camera_pose(cfg)
    mapper = MapperProcess(src.K, src.W, src.H, cfg["mapping"])  # optimization in its own process
    view_r = Renderer(src.K, src.W, src.H)  # full-resolution renderer for display/eval
    kf_sel = KeyframeSelector(cfg["keyframes"])
    mapper.start()

    capture_kf, orbit_on = True, True
    orbit_angle, t_start, n_frames, fps = 0.0, time.time(), 0, 0.0
    last_T_world_obj = None
    kf_sent = 0
    trail = collections.deque(maxlen=cfg["viewer"].get("trail_length", 150))
    cam_trail = collections.deque(maxlen=cfg["viewer"].get("camera_trail_length", 600))
    robot_mode = hasattr(cam_pose, "base_in_world")  # camera on the arm -> map views around the base
    FAR_AWAY = np.eye(4)
    FAR_AWAY[:3, 3] = 1e4  # "no marker": object box far outside the scene -> nothing masked
    pivot = None
    pose_log = open(os.path.join(args.out, "marker_poses.csv"), "w", encoding="utf-8")
    pose_log.write("t,x,y,z,qw,qx,qy,qz,marker_visible\n")
    from geometry import np_quat_from_R  # noqa: E402
    win = "object_gs  (q quit | s save | k keyframes on/off | o orbit)"
    try:
        while True:
            frame = src.read()
            T_world_cam = cam_pose.get(frame.timestamp)
            if args.source == "synthetic":  # emulate a marker tracker with realistic noise
                T_cam_obj, info = src.noisy(np_inv_T(T_world_cam) @ frame.gt_T_cam_obj), None
            else:
                T_cam_obj, info = tracker.update(frame.color_bgr, frame.depth)

            if T_cam_obj is not None:
                T_world_obj = T_world_cam @ T_cam_obj
                last_T_world_obj = T_world_obj
                trail.append(T_world_obj[:3, 3].copy())
                pivot = T_world_obj[:3, 3].copy() if pivot is None else 0.98 * pivot + 0.02 * T_world_obj[:3, 3]
                q = np_quat_from_R(T_world_obj[:3, :3])
                pose_log.write(f"{frame.timestamp:.4f},{','.join(f'{v:.5f}' for v in T_world_obj[:3, 3])},"
                               f"{','.join(f'{v:.5f}' for v in q)},1\n")
            cam_trail.append(T_world_cam[:3, 3].copy())

            # Keyframes: whenever the camera (or the marker) moved enough and the arm is slow
            # enough for the joint angles to match the image. In track mode the map grows even
            # while the marker is out of view (the marker box is then simply not masked).
            if T_cam_obj is not None:
                T_wo_kf = T_world_cam @ T_cam_obj
            elif track and robot_mode:
                T_wo_kf = FAR_AWAY
            else:
                T_wo_kf = None
            if (capture_kf and T_wo_kf is not None and cam_pose.is_stationary(frame.timestamp)
                    and kf_sel(T_world_cam, T_wo_kf if T_cam_obj is not None else None, frame.timestamp)):
                mapper.add_keyframe(frame.color_bgr, frame.depth, T_world_cam, T_wo_kf,
                                    build_loss_mask(frame, info, cfg["masking"]))
                kf_sent += 1

            n_frames += 1
            el = time.time() - t_start
            fps = n_frames / max(el, 1e-6)
            snap = mapper.snapshot()  # also refreshes mapper.stats
            st = mapper.stats
            if not args.headless:
                live = frame.color_bgr if info is None else draw_overlay(frame.color_bgr, info, T_cam_obj, src.K, src.dist)
                live = label(live.copy(), f"input {fps:.0f}fps  marker={'OK' if T_cam_obj is not None else 'lost'}  kf={'on' if capture_kf else 'off'}")
                if T_cam_obj is not None:
                    live = put_bottom(live, pose_text(T_world_cam @ T_cam_obj))
                if track and robot_mode and snap is not None:
                    orbit_angle = orbit_angle + 0.01 if orbit_on else orbit_angle
                    cur = T_world_cam @ T_cam_obj if T_cam_obj is not None else None
                    rend, orb, top = render_map_views(view_r, snap, src.K, T_world_cam, cur, list(trail),
                                                      list(cam_trail), cam_pose.base_in_world(), orbit_angle,
                                                      cfg["aruco"]["marker_size"], src, cfg["viewer"])
                    rend = label(rend, f"3DGS (current view)  it={st['iter']} ({st['it_per_s']:.0f}/s) kf={st['keyframes']} N={st['n_bg']}")
                    orb = label(orb, "map (orbit around robot)  white = camera, green = path")
                    dep = label(top, "map (top view, up = start direction)  red = robot base")
                elif track and snap is not None and pivot is not None:
                    orbit_angle = 0.6 * np.sin(time.time() * 0.5) if orbit_on else orbit_angle
                    cur = T_world_cam @ T_cam_obj if T_cam_obj is not None else None
                    rend, orb, top = render_track_views(view_r, snap, src.K, T_world_cam, cur, list(trail), pivot,
                                                        orbit_angle, cfg["aruco"]["marker_size"], src)
                    rend = label(rend, f"3DGS + marker  it={st['iter']} ({st['it_per_s']:.0f}/s) kf={st['keyframes']} N={st['n_bg']}")
                    orb = label(orb, "3DGS scene (orbit)  white = camera, orange = trail")
                    dep = label(top, "3DGS scene (top view)")
                elif not track and snap is not None and last_T_world_obj is not None:
                    orbit_angle += 0.03 if orbit_on else 0.0
                    rend, dep, orb = render_views(view_r, snap, T_world_cam,
                                                  last_T_world_obj @ mapper.latest_object_correction(),
                                                  orbit_angle, cfg["viewer"]["orbit_distance"])
                    rend = label(rend, f"render  it={st['iter']} ({st['it_per_s']:.0f}/s) kf={st['keyframes']}")
                    dep = label(depth_vis(dep), "render depth")
                    orb = label(orb, f"object only  N={st['n_obj']}  bg N={st['n_bg']}")
                else:
                    blank = np.zeros_like(frame.color_bgr)
                    rend, dep, orb = label(blank.copy(), "waiting for marker..."), blank.copy(), blank.copy()
                grid = np.vstack([np.hstack([live, rend]), np.hstack([orb, dep])])
                s = cfg["viewer"]["scale"]
                cv2.imshow(win, cv2.resize(grid, None, fx=s, fy=s))
                if args.duration and el > args.duration - 0.1:
                    cv2.imwrite(os.path.join(args.out, "viewer_last.png"), grid)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    ok = mapper.save(args.out)
                    print(f"[save] {os.path.abspath(args.out)} {'ok' if ok else 'TIMEOUT'}")
                if key == ord("k"):
                    capture_kf = not capture_kf
                if key == ord("o"):
                    orbit_on = not orbit_on
            elif n_frames % 30 == 0:
                print(f"t={el:5.1f}s fps={fps:4.1f} iter={st['iter']} ({st['it_per_s']:.0f}/s) "
                      f"kf={st['keyframes']}/{kf_sent} N_obj={st['n_obj']} N_bg={st['n_bg']} loss={st['loss']:.4f}", flush=True)
            if args.duration and el > args.duration:
                break
    finally:
        pose_log.close()
        t_save = time.time()
        ok = mapper.save(args.out)
        print(f"[save] took {time.time() - t_save:.1f}s")
        print(f"[save] {os.path.abspath(args.out)} {'ok' if ok else 'TIMEOUT'}")
        snap = mapper.snapshot()
        mapper.stop()
        if args.source == "synthetic" and snap is not None:
            if track:
                print(f"[eval] background vs GT without the moving box: PSNR={evaluate_track(src, snap, view_r, args.out):.2f} dB")
            else:
                pf, po = evaluate_synthetic(src, snap, view_r, args.out)
                print(f"[eval] unseen poses: PSNR full={pf:.2f} dB  object region={po:.2f} dB")
        src.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
