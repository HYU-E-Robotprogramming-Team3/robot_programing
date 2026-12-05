"""Printable ArUco markers / ChArUco board at an exact physical size.

  python tools/make_markers.py marker --id 10 --size-mm 50
  python tools/make_markers.py charuco --squares 7 5 --square-mm 30 --marker-mm 22

Print at 100% scale ("actual size", no fit-to-page) and MEASURE the printed black
square with a ruler; put the measured value in config.yaml (aruco.marker_size).
"""
import argparse
import os

import cv2
import numpy as np

DPI = 300


def mm2px(mm):
    return int(round(mm / 25.4 * DPI))


def save_with_dpi(path, img):
    from PIL import Image

    Image.fromarray(img).save(path, dpi=(DPI, DPI))
    print(f"saved {os.path.abspath(path)}  ({img.shape[1]}x{img.shape[0]} px @ {DPI} dpi)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    m = sub.add_parser("marker")
    m.add_argument("--id", type=int, nargs="+", default=[10])
    m.add_argument("--size-mm", type=float, default=50)
    m.add_argument("--dict", default="DICT_4X4_50")
    c = sub.add_parser("charuco")
    c.add_argument("--squares", type=int, nargs=2, default=[7, 5])
    c.add_argument("--square-mm", type=float, default=30)
    c.add_argument("--marker-mm", type=float, default=22)
    c.add_argument("--dict", default="DICT_5X5_100")
    ap.add_argument("--out", default="markers")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, a.dict))

    if a.kind == "marker":
        side = mm2px(a.size_mm)
        quiet = mm2px(max(5.0, a.size_mm * 0.25))  # white border needed for detection
        for i in a.id:
            img = np.full((side + 2 * quiet, side + 2 * quiet), 255, np.uint8)
            img[quiet:quiet + side, quiet:quiet + side] = cv2.aruco.generateImageMarker(d, i, side)
            cv2.putText(img, f"{a.dict} id={i}  {a.size_mm:g} mm", (quiet, quiet // 2 + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
            save_with_dpi(os.path.join(a.out, f"aruco_{i}_{a.size_mm:g}mm.png"), img)
    else:
        sx, sy = a.squares
        board = cv2.aruco.CharucoBoard((sx, sy), a.square_mm / 1000, a.marker_mm / 1000, d)
        margin = mm2px(10)
        img = board.generateImage((mm2px(sx * a.square_mm) + 2 * margin, mm2px(sy * a.square_mm) + 2 * margin),
                                  marginSize=margin)
        save_with_dpi(os.path.join(a.out, f"charuco_{sx}x{sy}_{a.square_mm:g}mm_{a.marker_mm:g}mm.png"), img)


if __name__ == "__main__":
    main()
