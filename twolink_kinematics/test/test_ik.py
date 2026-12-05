"""역기구학 검증: 구한 관절각으로 정기구학을 계산하면 마커가 광축 위, 지정한 거리에 와야 한다."""
import math

import numpy as np
import pytest
from twolink_kinematics.arm_model import ArmGeometry, base_to_camera
from twolink_kinematics.ik import (
    camera_ik_all, camera_ik_offset, near, pick_branch, virtual_elbow)

GEOMETRY = ArmGeometry()


@pytest.mark.parametrize('marker', [(0.45, 0.0), (0.30, 0.25), (-0.10, 0.40), (0.35, -0.20)])
@pytest.mark.parametrize('distance', [0.25, 0.30, 0.35])
def test_solutions_put_marker_on_optical_axis(marker, distance):
    solutions, actual, reachable = camera_ik_all(np.array(marker), distance, GEOMETRY)
    assert reachable
    assert actual == pytest.approx(distance)
    for q in solutions:
        x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
        assert x_cam == pytest.approx(0.0, abs=1e-9)
        assert z_cam == pytest.approx(distance)


@pytest.mark.parametrize('marker', [(0.45, 0.0), (0.05, 0.30), (-0.10, 0.40)])
@pytest.mark.parametrize('lateral', [-0.02, 0.0, 0.03])
def test_offset_solutions_put_marker_at_camera_coordinates(marker, lateral):
    solutions = camera_ik_offset(np.array(marker), lateral, 0.29, GEOMETRY)
    assert len(solutions) == 2
    for q in solutions:
        x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
        assert x_cam == pytest.approx(lateral, abs=1e-9)
        assert z_cam == pytest.approx(0.29)


def test_offset_solutions_are_empty_when_out_of_reach():
    assert camera_ik_offset(np.array([0.05, 0.10]), 0.0, 0.30, GEOMETRY) == []


def test_branches_match_virtual_elbow_sign():
    marker = np.array([0.45, 0.05])
    solutions, _, _ = camera_ik_all(marker, 0.30, GEOMETRY)
    plus, minus = pick_branch(solutions, 1), pick_branch(solutions, -1)
    assert virtual_elbow(marker, plus[0], GEOMETRY.link1_length) > 0.0
    assert virtual_elbow(marker, minus[0], GEOMETRY.link1_length) < 0.0


def test_unreachable_distance_falls_back_to_reachable_one():
    # 마커가 멀어서 0.30 m까지 다가갈 수 없으면, 닿는 거리로 바꾸고 마커는 중앙에 둔다.
    marker = (0.80, 0.10)
    solutions, actual, reachable = camera_ik_all(np.array(marker), 0.30, GEOMETRY)
    assert not reachable
    assert actual > 0.30
    x_cam, z_cam = base_to_camera(solutions[0][0], solutions[0][1], *marker, GEOMETRY)
    assert x_cam == pytest.approx(0.0, abs=1e-6)
    assert z_cam == pytest.approx(actual, abs=1e-6)


def test_near_keeps_angle_continuous():
    q = near(np.array([-3.10, 0.2]), np.array([3.12, 0.2 + 2.0 * math.pi]))
    assert q == pytest.approx([3.12 + (2.0 * math.pi - 6.22), 0.2 + 2.0 * math.pi])
