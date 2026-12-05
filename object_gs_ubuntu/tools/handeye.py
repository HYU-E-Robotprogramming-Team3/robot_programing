"""Eye-in-hand calibration (camera on the robot flange): finds T_ee_cam.

1) Capture (RealSense, board fixed on the table):
     python tools/handeye.py capture --out calib_data
   Move the robot to 15-25 poses (big rotations, mixed axes, board fills >1/3 of the
   image). At each pose press SPACE; the image is saved. Write the robot flange pose
   for every saved image into calib_data/poses.csv:
     image,x,y,z,qw,qx,qy,qz        (T_base_ee, meters + unit quaternion)
   (or use rx,ry,rz in degrees, XYZ-extrinsic, instead of qw..qz: --euler)

2) Solve:
     python tools/handeye.py solve --data calib_data
   Prints T_ee_cam for several methods and checks consistency: the board pose in
   the base frame T_base_board = T_base_ee @ T_ee_cam @ T_cam_board must be the same
   for every image (target: < 2 mm, < 0.5 deg spread).
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from geometry import np_R_from_quat, np_T, rotation_angle_deg  # noqa: E402

METHODS = {"PARK": cv2.CALIB_HAND_EYE_PARK, "TSAI": cv2.CALIB_HAND_EYE_TSAI,
           "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS, "HORAUD": cv2.CALIB_HAND_EYE_HORAUD}


def make_board(a):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))
    return cv2.aruco.CharucoBoard(tuple(a.squares), a.square_mm / 1000, a.marker_mm / 1000, d)


def board_pose(gray, board, K, dist, min_corners=8):
    det = cv2.aruco.CharucoDetector(board)
    ch_corners, ch_ids, _, _ = det.detectBoard(gray)
    if ch_ids is None or len(ch_ids) < min_corners:
        return None, 0, None
    obj, img = board.matchImagePoints(ch_corners, ch_ids)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return None, 0, None
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    err = float(np.sqrt(((proj.reshape(-1, 2) - img.reshape(-1, 2)) ** 2).sum(1).mean()))
    return np_T(cv2.Rodrigues(rvec)[0], tvec.reshape(3)), len(ch_ids), err


def capture(a):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from sources import RealSenseSource

    os.makedirs(a.out, exist_ok=True)
    src = RealSenseSource(1280, 720, 30)
    json.dump({"K": src.K.tolist(), "dist": src.dist.tolist(), "width": src.W, "height": src.H},
              open(os.path.join(a.out, "intrinsics.json"), "w"), indent=1)
    board = make_board(a)
    n = len([f for f in os.listdir(a.out) if f.endswith(".png")])
    print("SPACE = save, q = quit")
    while True:
        fr = src.read()
        gray = cv2.cvtColor(fr.color_bgr, cv2.COLOR_BGR2GRAY)
        T, nc, err = board_pose(gray, board, src.K, src.dist)
        vis = fr.color_bgr.copy()
        if T is not None:
            cv2.drawFrameAxes(vis, src.K, src.dist, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], 0.05)
        cv2.putText(vis, f"saved {n}  corners {nc}  reproj {err if err else 0:.2f}px", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if T is not None else (0, 0, 255), 2)
        cv2.imshow("handeye capture", cv2.resize(vis, None, fx=0.6, fy=0.6))
        k = cv2.waitKey(1) & 0xFF
        if k == ord("q"):
            break
        if k == ord(" ") and T is not None:
            name = f"img_{n:03d}.png"
            cv2.imwrite(os.path.join(a.out, name), fr.color_bgr)
            print(f"saved {name} -> now add its robot pose to poses.csv")
            n += 1
    src.close()


def load_poses(path, euler):
    poses = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            t = [float(r["x"]), float(r["y"]), float(r["z"])]
            if euler:
                from scipy.spatial.transform import Rotation

                R = Rotation.from_euler("xyz", [float(r["rx"]), float(r["ry"]), float(r["rz"])], degrees=True).as_matrix()
            else:
                R = np_R_from_quat(np.array([float(r[k]) for k in ("qw", "qx", "qy", "qz")]))
            poses[r["image"]] = np_T(R, t)
    return poses


def solve_pairs(T_base_ee_list, T_cam_board_list):
    out = {}
    for name, m in METHODS.items():
        R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_base_ee_list], [T[:3, 3] for T in T_base_ee_list],
                                    [T[:3, :3] for T in T_cam_board_list], [T[:3, 3] for T in T_cam_board_list],
                                    method=m)
        X = np_T(R, t.reshape(3))
        boards = [A @ X @ B for A, B in zip(T_base_ee_list, T_cam_board_list)]
        P = np.array([b[:3, 3] for b in boards])
        t_spread = float(np.linalg.norm(P - P.mean(0), axis=1).max() * 1000)
        r_spread = max(rotation_angle_deg(boards[0][:3, :3].T @ b[:3, :3]) for b in boards)
        out[name] = (X, t_spread, r_spread)
    return out


def solve(a):
    intr = json.load(open(os.path.join(a.data, "intrinsics.json")))
    K, dist = np.array(intr["K"]), np.array(intr["dist"])
    poses = load_poses(os.path.join(a.data, "poses.csv"), a.euler)
    board = make_board(a)
    A, B = [], []
    for name in sorted(poses):
        img = cv2.imread(os.path.join(a.data, name), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"skip {name}: image missing")
            continue
        T, nc, err = board_pose(img, board, K, dist)
        if T is None or err > a.max_reproj:
            print(f"skip {name}: board not found / reproj {err}")
            continue
        A.append(poses[name])
        B.append(T)
    print(f"{len(A)} usable pairs")
    if len(A) < 5:
        sys.exit("need at least 5 (better 15+) pairs")
    res = solve_pairs(A, B)
    for name, (X, ts, rs) in res.items():
        print(f"{name:11s} spread {ts:6.2f} mm {rs:5.2f} deg   t_ee_cam = {np.round(X[:3, 3], 4)}")
    best = min(res, key=lambda k: res[k][1])
    X = res[best][0]
    print(f"\nbest: {best}\nT_ee_cam =\n{np.array2string(X, precision=6, suppress_small=True)}")
    out = os.path.join(a.data, "T_ee_cam.json")
    json.dump({"method": best, "T_ee_cam": X.tolist(), "spread_mm": res[best][1], "spread_deg": res[best][2]},
              open(out, "w"), indent=1)
    print(f"saved {os.path.abspath(out)}")
    if res[best][1] > 5:
        print("WARNING: spread > 5 mm. Use more poses with larger, more varied rotations.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for p in (sub.add_parser("capture"), sub.add_parser("solve")):
        p.add_argument("--squares", type=int, nargs=2, default=[7, 5])
        p.add_argument("--square-mm", type=float, default=30)
        p.add_argument("--marker-mm", type=float, default=22)
        p.add_argument("--dict", default="DICT_5X5_100")
    sub.choices["capture"].add_argument("--out", default="calib_data")
    sub.choices["solve"].add_argument("--data", default="calib_data")
    sub.choices["solve"].add_argument("--euler", action="store_true")
    sub.choices["solve"].add_argument("--max-reproj", type=float, default=1.0)
    a = ap.parse_args()
    capture(a) if a.cmd == "capture" else solve(a)


if __name__ == "__main__":
    main()
