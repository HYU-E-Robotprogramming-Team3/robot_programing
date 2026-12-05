"""가짜 마커, 임시 제어 규칙, 가짜 로봇을 묶어 한 바퀴가 수렴하는지 검증."""
import math

import pytest
from twolink_bringup.fake_marker import observe_marker
from twolink_bringup.fake_robot import step_toward
from twolink_kinematics.arm_model import ArmGeometry, marker_normal_in_camera
from twolink_kinematics.tracker import compute_joint_target, marker_bearing

GEOMETRY = ArmGeometry()


def test_marker_in_front_is_visible_and_faces_camera():
    x_cam, z_cam, quaternion = observe_marker(0.0, 0.0, 0.5, 0.05, math.pi, GEOMETRY)
    # 카메라는 (0.203, 0.05)에서 +x를 바라보므로 마커는 정면 0.297 m에 있다.
    assert (x_cam, z_cam) == pytest.approx((0.0, 0.297))
    assert marker_normal_in_camera(*quaternion) == pytest.approx((0.0, -1.0), abs=1e-9)


def test_marker_orientation_round_trip():
    # 마커 법선이 base에서 150도 방향이면 카메라 광축 기준으로도 150도이다.
    yaw = math.radians(150.0)
    _, _, quaternion = observe_marker(0.0, 0.0, 0.5, 0.05, yaw, GEOMETRY)
    assert marker_normal_in_camera(*quaternion) == pytest.approx((-math.sin(yaw), math.cos(yaw)))


def test_marker_not_visible():
    assert observe_marker(0.0, 0.0, -0.5, 0.0, 0.0, GEOMETRY) is None       # 카메라 뒤
    assert observe_marker(0.0, 0.0, 0.3, 0.5, math.pi, GEOMETRY) is None    # 시야각 밖
    assert observe_marker(0.0, 0.0, 0.5, 0.05, 0.0, GEOMETRY) is None       # 뒷면
    assert observe_marker(0.0, 0.0, 3.0, 0.05, math.pi, GEOMETRY) is None   # 너무 멂


def test_closed_loop_centers_marker():
    q1, q2 = 0.0, 0.0
    marker = (0.45, 0.15, math.pi)
    rate, max_speed = 10.0, 1.5
    target = (q1, q2)
    for _ in range(50):  # 5초
        observation = observe_marker(q1, q2, *marker, GEOMETRY)
        assert observation is not None
        target = compute_joint_target(target[0], q2, observation[0], observation[1])
        q1 = step_toward(q1, target[0], max_speed / rate)
        q2 = step_toward(q2, target[1], max_speed / rate)
    x_cam, z_cam, _ = observe_marker(q1, q2, *marker, GEOMETRY)
    assert q1 == pytest.approx(0.0)
    assert abs(marker_bearing(x_cam, z_cam)) < math.radians(0.5)
