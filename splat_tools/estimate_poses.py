#!/usr/bin/env python3
"""사진 사본에서 카메라 자세를 추정하여 3DGRUT가 읽는 COLMAP 데이터 세트를 만든다.

<dataset>/selected 의 사진으로 특징점 추출, 매칭, 자세 계산을 차례로 수행한다.
자세 계산은 모델을 여러 개 만들 수 있으므로, 등록된 사진이 가장 많은 모델을 고른다.
마지막으로 렌즈 왜곡을 보정한 사진과 핀홀 카메라 모델을 <dataset>/undistorted 에 저장한다.
3DGRUT 학습에는 <dataset>/undistorted 를 path로 지정한다.

왜곡 보정을 하는 이유: 설치된 nvidia-ncore 20.1.0에서는 3DGRUT(dfd3d54)의 왜곡 카메라
모델 로더가 동작하지 않으므로, 핀홀 모델로 바꾸어 3DGRUT를 수정하지 않고 읽히게 한다.

실행 예 ((3dgrut) conda 환경):
    python splat_tools/estimate_poses.py --dataset "$HOME/workspace/data/room_splat"
"""

import argparse
import shutil
import sys
import time
from pathlib import Path

import pycolmap


def main() -> int:
    parser = argparse.ArgumentParser(description="Estimate camera poses with COLMAP for a 3DGRUT dataset.")
    parser.add_argument("--dataset", required=True, type=Path, help="dataset folder that contains selected/")
    parser.add_argument("--camera_model", default="SIMPLE_RADIAL", help="COLMAP camera model used for pose estimation")
    parser.add_argument(
        "--matcher",
        choices=["exhaustive", "sequential"],
        default="exhaustive",
        help="exhaustive compares every pair; sequential compares neighbours in name order only",
    )
    args = parser.parse_args()

    image_dir = args.dataset / "selected"
    database_path = args.dataset / "database.db"
    model_dir = args.dataset / "colmap_models"
    undistorted_dir = args.dataset / "undistorted"
    sparse_dir = undistorted_dir / "sparse" / "0"

    if not image_dir.is_dir():
        print(f"ERROR: image folder not found: {image_dir}", file=sys.stderr)
        return 1
    image_count = sum(1 for p in image_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if image_count == 0:
        print(f"ERROR: no images in {image_dir}", file=sys.stderr)
        return 1

    # 이전 실행의 결과를 덮어쓰지 않도록, 결과물이 이미 있으면 중단한다.
    for existing in (database_path, model_dir, undistorted_dir):
        if existing.exists():
            print(f"ERROR: {existing} already exists; move or remove it yourself before running again", file=sys.stderr)
            return 1

    if not pycolmap.has_cuda:
        print("ERROR: this pycolmap build has no CUDA support", file=sys.stderr)
        return 1
    device = pycolmap.Device.cuda

    # 모든 사진을 같은 카메라로 찍었으므로 카메라 하나를 공유한다.
    reader_options = pycolmap.ImageReaderOptions()
    reader_options.camera_model = args.camera_model
    extraction_options = pycolmap.FeatureExtractionOptions()
    extraction_options.use_gpu = True

    print(f"[1/4] Extracting features from {image_count} images")
    started = time.time()
    pycolmap.extract_features(
        database_path,
        image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader_options,
        extraction_options=extraction_options,
        device=device,
    )
    print(f"      done in {time.time() - started:.0f} s")

    with pycolmap.Database.open(database_path) as database:
        prior = database.read_all_cameras()[0]
    if not prior.has_prior_focal_length:
        # EXIF가 없으면 초점 거리 초기값이 부정확하여 추정 결과가 틀어질 수 있다.
        print("WARNING: no focal length found in EXIF; the estimated focal length may be wrong")

    print(f"[2/4] Matching features ({args.matcher})")
    started = time.time()
    if args.matcher == "exhaustive":
        pycolmap.match_exhaustive(database_path, device=device)
    else:
        pycolmap.match_sequential(database_path, device=device)
    print(f"      done in {time.time() - started:.0f} s")

    print("[3/4] Estimating camera poses")
    started = time.time()
    model_dir.mkdir(parents=True)
    models = pycolmap.incremental_mapping(database_path, image_dir, model_dir)
    print(f"      done in {time.time() - started:.0f} s")
    if not models:
        print("ERROR: COLMAP could not build any model", file=sys.stderr)
        return 1

    for index, model in sorted(models.items()):
        print(f"Model {index}: {model.num_reg_images()} images, {model.num_points3D()} points")

    # 등록된 사진이 가장 많은 모델을 고른다.
    best_index, best = max(models.items(), key=lambda item: item[1].num_reg_images())
    registered = {image.name for image in best.images.values() if image.has_pose}
    missing = sorted(p.name for p in image_dir.iterdir() if p.is_file() and p.name not in registered)
    camera = next(iter(best.cameras.values()))

    # 렌즈 왜곡을 보정한 사진과 핀홀 카메라 모델을 만든다.
    print("[4/4] Undistorting images")
    started = time.time()
    pycolmap.undistort_images(undistorted_dir, model_dir / str(best_index), image_dir)
    # 3DGRUT는 sparse/0 아래에서 모델을 찾으므로, 왜곡 보정 결과를 그 위치로 옮긴다.
    sparse_dir.mkdir()
    for file in (undistorted_dir / "sparse").iterdir():
        if file.is_file():
            shutil.move(str(file), str(sparse_dir / file.name))
    print(f"      done in {time.time() - started:.0f} s")
    pinhole = next(iter(pycolmap.Reconstruction(sparse_dir).cameras.values()))

    print(f"Selected model {best_index}")
    print(f"Registered images: {len(registered)} / {image_count}")
    print(f"3D points: {best.num_points3D()}")
    print(f"Mean reprojection error: {best.compute_mean_reprojection_error():.3f} px")
    print(f"Estimated camera: {camera.model.name} {camera.width}x{camera.height} params {[round(float(v), 4) for v in camera.params]}")
    print(f"Undistorted camera: {pinhole.model.name} {pinhole.width}x{pinhole.height} params {[round(float(v), 4) for v in pinhole.params]}")
    if missing:
        print(f"Images without a pose ({len(missing)}): {' '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}")
    print(f"Wrote dataset for 3DGRUT to {undistorted_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
