#!/usr/bin/env python3
"""연속 촬영한 사진에서 학습에 쓸 사진을 골라, 똑바로 세운 축소 사본을 만든다.

촬영 순서대로 사진을 목표 장수(기본 600)만큼의 묶음으로 고르게 나누고,
묶음마다 가장 선명한 1장을 고른다.
고른 사진은 EXIF 방향 값을 픽셀에 반영하여 똑바로 세우고, 긴 변을 줄여서 저장한다.
COLMAP이 초점 거리를 EXIF에서 읽으므로, 사본에는 EXIF를 그대로 남긴다(방향 값만 제거).
원본 사진은 읽기만 한다.

--min_edge_strength를 주면, 묶음으로 나누기 전에 선명한 윤곽이 전혀 없는 사진(초점이 맞지 않았거나
흔들린 사진)을 먼저 제외한다. 쓸 만한 사진을 모두 쓰려면 --count를 사진 수 이상으로 준다.

실행 예 ((3dgrut) conda 환경):
    python splat_tools/prepare_photos.py \
        --source "$HOME/Downloads/3dgs_images _data" \
        --output "$HOME/workspace/data/room_splat"
"""

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

# 선명도를 잴 때 쓰는 축소 크기 (JPEG 디코더의 축소 디코딩을 이용하므로 빠름)
SHARPNESS_DECODE_SIZE = (1008, 1008)


def measure_sharpness(path: Path) -> float:
    """라플라시안 분산을 선명도 값으로 돌려준다. 값이 클수록 선명하다."""
    with Image.open(path) as image:
        image.draft("L", SHARPNESS_DECODE_SIZE)
        gray = np.asarray(image.convert("L"))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def measure_edge_strength(path: Path) -> float:
    """원본 해상도에서 가장 강한 윤곽의 세기(기울기 크기의 상위 0.1% 값)를 돌려준다.

    라플라시안 분산은 벽처럼 단조로운 장면에서도 낮게 나오므로, 흐린 사진을 걸러 내는 기준으로는
    사진 안에 선명한 윤곽이 하나라도 있는지를 보는 이 값을 쓴다.
    """
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))[::2, ::2]
    gradient_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    gradient_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    return float(np.percentile(np.hypot(gradient_x, gradient_y), 99.9))


def write_upright_copy(source: Path, target: Path, long_side: int, quality: int) -> tuple[int, int]:
    """방향을 보정하고 긴 변을 long_side로 줄인 사본을 저장한 뒤, 사본의 크기를 돌려준다."""
    with Image.open(source) as image:
        # exif_transpose는 픽셀을 회전시키고, EXIF의 방향 값을 지운 영상을 돌려준다.
        upright = ImageOps.exif_transpose(image)
        exif = upright.getexif()
        upright.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
        upright.save(target, quality=quality, exif=exif)
        return upright.size


def main() -> int:
    parser = argparse.ArgumentParser(description="Select sharp photos and write upright, downscaled copies.")
    parser.add_argument("--source", required=True, type=Path, help="folder with the original JPG photos")
    parser.add_argument("--output", required=True, type=Path, help="dataset folder; copies go to <output>/selected")
    parser.add_argument("--count", type=int, default=600, help="number of photos to keep")
    parser.add_argument("--long_side", type=int, default=2016, help="long side of the copies in pixels")
    parser.add_argument("--quality", type=int, default=95, help="JPEG quality of the copies")
    parser.add_argument(
        "--min_edge_strength",
        type=float,
        default=0.0,
        help="drop photos whose strongest edges are weaker than this (0 keeps every photo as a candidate)",
    )
    parser.add_argument("--workers", type=int, default=8, help="number of threads")
    args = parser.parse_args()

    if not args.source.is_dir():
        print(f"ERROR: source folder not found: {args.source}", file=sys.stderr)
        return 1
    if args.count < 1:
        print("ERROR: --count must be 1 or larger", file=sys.stderr)
        return 1

    # 기존 결과와 섞이지 않도록, 사본 폴더에 파일이 있으면 중단한다.
    image_dir = args.output / "selected"
    if image_dir.exists() and any(image_dir.iterdir()):
        print(f"ERROR: {image_dir} already contains files; choose another --output or empty it yourself", file=sys.stderr)
        return 1

    photos = sorted(p for p in args.source.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
    if not photos:
        print(f"ERROR: no JPG photos in {args.source}", file=sys.stderr)
        return 1
    print(f"Found {len(photos)} photos in {args.source}")

    # 선명한 윤곽이 전혀 없는 사진을 후보에서 뺀다.
    dropped = []
    if args.min_edge_strength > 0:
        with ThreadPoolExecutor(args.workers) as pool:
            edge_strength = list(pool.map(measure_edge_strength, photos))
        dropped = [(photo, edge) for photo, edge in zip(photos, edge_strength) if edge < args.min_edge_strength]
        photos = [photo for photo, edge in zip(photos, edge_strength) if edge >= args.min_edge_strength]
        print(f"Dropped {len(dropped)} photos without sharp edges: {' '.join(photo.name for photo, _ in dropped)}")
        if not photos:
            print("ERROR: every photo is below --min_edge_strength", file=sys.stderr)
            return 1

    with ThreadPoolExecutor(args.workers) as pool:
        sharpness = list(pool.map(measure_sharpness, photos))
    print("Measured sharpness of all photos")

    # 이름 순서(촬영 순서)대로 count개의 묶음으로 고르게 나누고,
    # 묶음마다 선명도가 가장 높은 사진을 고른다.
    count = min(args.count, len(photos))
    bounds = [round(i * len(photos) / count) for i in range(count + 1)]
    group_of = [0] * len(photos)
    selected = []
    for group_index in range(count):
        group = range(bounds[group_index], bounds[group_index + 1])
        for index in group:
            group_of[index] = group_index
        selected.append(max(group, key=lambda index: sharpness[index]))

    image_dir.mkdir(parents=True, exist_ok=True)

    def copy_one(index: int) -> tuple[int, int]:
        target = image_dir / (photos[index].stem + ".jpg")
        return write_upright_copy(photos[index], target, args.long_side, args.quality)

    with ThreadPoolExecutor(args.workers) as pool:
        sizes = list(pool.map(copy_one, selected))

    # 어떤 사진을 골랐는지 기록으로 남긴다.
    chosen = set(selected)
    with open(args.output / "selection.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["name", "group", "sharpness", "selected"])
        for index, photo in enumerate(photos):
            writer.writerow([photo.name, group_of[index], f"{sharpness[index]:.1f}", int(index in chosen)])
        # 윤곽 기준으로 제외한 사진은 묶음 번호 -1로 기록한다(선명도 칸에는 윤곽의 세기를 적는다).
        for photo, edge in dropped:
            writer.writerow([photo.name, -1, f"{edge:.1f}", 0])

    kept = np.array([sharpness[index] for index in selected])
    print(f"Selected {len(selected)} of {len(photos)} photos")
    print(f"Sharpness of all photos:      median {np.median(sharpness):.0f}, min {np.min(sharpness):.0f}")
    print(f"Sharpness of selected photos: median {np.median(kept):.0f}, min {kept.min():.0f}")
    print(f"Copy sizes: {sorted(set(sizes))}")
    print(f"Wrote copies to {image_dir}")
    print(f"Wrote selection record to {args.output / 'selection.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
