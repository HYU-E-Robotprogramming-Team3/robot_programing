"""가짜 마커, 추종 로직, 가짜 로봇을 묶어 한 바퀴가 수렴하는지 검증."""
import math

import pytest
from twolink_bringup.fake_marker import observe_marker
from twolink_bringup.fake_robot import step_toward
from twolink_kinematics.arm_model import (
    ArmGeometry, base_to_camera, camera_pose, marker_normal_in_camera, wrap_angle)
from twolink_kinematics.tracker import Tracker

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


def simulate(marker, q_start, seconds=6.0):
    """실제 실행과 같은 주기로 돌린다: 마커 30 Hz, 제어 20 Hz, 로봇 상태 10 Hz.

    반환: (마지막 관절각, 추종기)
    """
    tracker = Tracker(GEOMETRY)
    q, target = list(q_start), list(q_start)
    for tick in range(int(seconds * 60)):
        now = tick / 60.0
        if tick % 6 == 0:
            previous = list(q)
            q = [step_toward(a, b, 1.5 * 0.1) for a, b in zip(q, target)]
            tracker.update_state(q[0], q[1], (q[0] - previous[0]) / 0.1,
                                 (q[1] - previous[1]) / 0.1, now)
        if tick % 2 == 0:
            observation = observe_marker(q[0], q[1], *marker, GEOMETRY)
            if observation is not None:
                tracker.update_marker(observation[0], observation[1], observation[2], now)
        if tick % 3 == 0:
            command = tracker.step(now, 0.05)
            if command is not None:
                target = [float(command[0]), float(command[1])]
    return q, tracker


def facing_error(q, marker):
    """카메라 광축이 마커 법선의 정반대 방향에서 벗어난 각도 [rad]."""
    _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
    return wrap_angle(heading - (marker[2] + math.pi))


def test_closed_loop_centers_marker_and_keeps_distance():
    # 어떤 자세에서 카메라 정면 0.30 m 지점에 카메라를 마주 보는 마커를 둔다.
    # 세 목표(중앙, 거리, 평행)를 동시에 만족하는 자세가 있는 배치이다.
    q_ideal = (0.6, -1.0)
    cam_x, cam_y, heading = camera_pose(q_ideal[0], q_ideal[1], GEOMETRY)
    marker = (cam_x + 0.30 * math.cos(heading), cam_y + 0.30 * math.sin(heading), heading + math.pi)

    q, tracker = simulate(marker, (0.75, -0.9))
    x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
    assert tracker.tracking
    assert abs(x_cam) < 0.005                       # 영상 중앙에서 5 mm 이내
    assert z_cam == pytest.approx(0.30, abs=0.01)   # 목표 거리 0.30 m
    assert abs(facing_error(q, marker)) < math.radians(2.0)
    assert q == pytest.approx(q_ideal, abs=0.03)


def test_closed_loop_trades_distance_for_facing():
    # 마커가 비스듬하면 거리를 조금 양보하고 더 평행한 자세를 고른다.
    marker = (0.45, 0.0, math.pi + math.radians(25.0))
    start = (-0.3, 0.3)   # 팔꿈치 + 쪽에서 시작
    q, tracker = simulate(marker, start)
    x_cam, _ = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
    assert abs(x_cam) < 0.005
    assert abs(facing_error(q, marker)) < abs(facing_error(start, marker))
    assert tracker.distance != pytest.approx(0.30, abs=0.005)


def test_closed_loop_stops_when_marker_disappears():
    marker = (0.50, 0.05, math.pi)
    q, tracker = simulate(marker, (0.4, -0.4), seconds=3.0)
    assert tracker.tracking
    # 마커가 사라진 뒤 1초 동안 로봇 상태만 들어온다.
    commands = []
    for tick in range(20):
        now = 3.0 + tick * 0.05
        tracker.update_state(q[0], q[1], 0.0, 0.0, now)
        commands.append(tracker.step(now, 0.05))
    assert not tracker.tracking
    assert sum(command is not None for command in commands[10:]) <= 1
    assert commands[-1] is None
