"""Stable object pose from ArUco markers.

- solvePnPGeneric + IPPE_SQUARE returns BOTH planar solutions.
- The ambiguity is resolved with the depth image (plane normal inside the marker),
  falling back to the solution closest to the previous pose.
- Small / high-error detections are rejected; pose is smoothed (EMA + slerp).
- Several markers on different faces are supported via T_marker_obj per id.
"""
import cv2
import numpy as np

from geometry import np_T, np_quat_from_R, np_R_from_quat, np_slerp, rotation_angle_deg


class MarkerTracker:
    def __init__(self, cfg, K, dist):
        self.K = np.asarray(K, np.float64)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, np.float64)
        d = getattr(cv2.aruco, cfg["dictionary"])
        self.detector = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(d), cv2.aruco.DetectorParameters()
        )
        s = float(cfg["marker_size"])
        self.obj_pts = np.array([[-s / 2, s / 2, 0], [s / 2, s / 2, 0],
                                 [s / 2, -s / 2, 0], [-s / 2, -s / 2, 0]], np.float32)
        # id -> T_marker_obj (pose of the object frame expressed in the marker frame)
        self.T_marker_obj = {int(k): np.asarray(v, np.float64).reshape(4, 4)
                             for k, v in cfg["object_markers"].items()}
        self.min_side_px = cfg.get("min_side_px", 30)
        self.max_reproj_px = cfg.get("max_reproj_px", 2.0)
        self.alpha_t = cfg.get("smooth_translation", 0.6)
        self.alpha_r = cfg.get("smooth_rotation", 0.6)
        self.max_jump_m = cfg.get("max_jump_m", 0.05)
        self.prev = None  # filtered T_cam_obj
        self.lost = 0

    # ------------------------------------------------------------------
    def _plane_normal(self, depth, corners):
        """Fit a plane to depth points inside the marker. Returns normal in camera frame
        pointing towards the camera, or None."""
        if depth is None:
            return None
        h, w = depth.shape
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, corners.astype(np.int32), 1)
        vs, us = np.nonzero(mask)
        if len(us) < 30:
            return None
        z = depth[vs, us]
        ok = (z > 0.05) & np.isfinite(z)
        if ok.sum() < 30:
            return None
        us, vs, z = us[ok], vs[ok], z[ok]
        x = (us - self.K[0, 2]) / self.K[0, 0] * z
        y = (vs - self.K[1, 2]) / self.K[1, 1] * z
        P = np.stack([x, y, z], 1)
        P = P - P.mean(0)
        n = np.linalg.svd(P, full_matrices=False)[2][-1]
        return n if n[2] < 0 else -n  # towards camera (camera looks along +z)

    def _marker_pose(self, c, depth):
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
            self.obj_pts, c, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if n == 0:
            return None, None
        sols = []
        for r, t, e in zip(rvecs, tvecs, errs.reshape(-1)):
            R, _ = cv2.Rodrigues(r)
            sols.append((np_T(R, t.reshape(3)), float(e)))
        normal = self._plane_normal(depth, c)
        if normal is not None and len(sols) > 1:
            # marker z-axis points out of the marker towards the camera
            best = max(sols, key=lambda s: float(s[0][:3, 2] @ normal))
        elif self.prev is not None and len(sols) > 1:
            best = min(sols, key=lambda s: rotation_angle_deg(s[0][:3, :3].T @ self.prev[:3, :3]))
        else:
            best = min(sols, key=lambda s: s[1])
        return best

    def update(self, color_bgr, depth=None):
        """Returns (T_cam_obj or None, info dict). depth in meters aligned to color."""
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        info = {"corners": [], "ids": [], "used": [], "marker_mask_corners": []}
        estimates = []
        best = {}  # id -> (side, corners): same id seen twice (e.g. on a screen) -> keep the biggest
        if ids is not None:
            for c, i in zip(corners, ids.reshape(-1)):
                c, i = c.reshape(4, 2), int(i)
                info["corners"].append(c)
                info["ids"].append(i)
                if i not in self.T_marker_obj:
                    continue
                side = np.mean(np.linalg.norm(c - np.roll(c, 1, 0), axis=1))
                if side >= self.min_side_px and side > best.get(i, (0, None))[0]:
                    best[i] = (side, c)
        for i, (side, c) in best.items():
            T_cam_marker, err = self._marker_pose(c, depth)
            if T_cam_marker is None or err > self.max_reproj_px:
                continue
            estimates.append((T_cam_marker @ self.T_marker_obj[i], side))
            info["used"].append(i)
            info["marker_mask_corners"].append(c)

        if not estimates:
            self.lost += 1
            if self.lost > 5:
                self.prev = None
            return None, info
        self.lost = 0

        # fuse markers: weighted by apparent size
        ws = np.array([e[1] for e in estimates], np.float64)
        ws /= ws.sum()
        t = sum(w * e[0][:3, 3] for w, e in zip(ws, estimates))
        q = np_quat_from_R(estimates[0][0][:3, :3])
        for (T, _), w, acc in zip(estimates[1:], ws[1:], np.cumsum(ws)[1:]):
            q = np_slerp(q, np_quat_from_R(T[:3, :3]), w / acc)
        meas = np_T(np_R_from_quat(q), t)

        if self.prev is None or np.linalg.norm(meas[:3, 3] - self.prev[:3, 3]) > self.max_jump_m:
            self.prev = meas
        else:
            t_f = self.alpha_t * meas[:3, 3] + (1 - self.alpha_t) * self.prev[:3, 3]
            q_f = np_slerp(np_quat_from_R(self.prev[:3, :3]), np_quat_from_R(meas[:3, :3]), self.alpha_r)
            self.prev = np_T(np_R_from_quat(q_f), t_f)
        return self.prev.copy(), info


def draw_overlay(img_bgr, info, T_cam_obj, K, dist, axis_len=0.05):
    out = img_bgr.copy()
    if info["corners"]:
        cv2.aruco.drawDetectedMarkers(out, [c.reshape(1, 4, 2) for c in info["corners"]],
                                      np.array(info["ids"]).reshape(-1, 1))
    if T_cam_obj is not None:
        rvec, _ = cv2.Rodrigues(T_cam_obj[:3, :3])
        cv2.drawFrameAxes(out, np.asarray(K, np.float64), np.zeros(5) if dist is None else dist,
                          rvec, T_cam_obj[:3, 3], axis_len)
    return out
