"""Tracker의 입력 처리, 목표 자세 계산, 정지 동작 검증."""
import math

import numpy as np
import pytest
from twolink_kinematics.arm_model import (
    ArmGeometry, base_to_camera, camera_pose, camera_to_base, wrap_angle)
from twolink_kinematics.ik import virtual_elbow
from twolink_kinematics.tracker import Tracker, TrackerConfig

FACING = (1.0, 0.0, 0.0, 0.0)   # 카메라를 정면으로 보는 마커의 자세
GEOMETRY = ArmGeometry()
START = (0.3, 1.2)              # 추종을 시작하는 관절각 [rad]


def place_marker(distance, rotation_deg):
    """START 자세의 카메라 정면 distance [m]에 마커를 두고 수직축으로 rotation_deg만큼 돌린다.

    반환: (마커의 base 좌표, 마커 법선의 base 수평면 각도 [rad])
    """
    marker = camera_to_base(START[0], START[1], 0.0, distance, GEOMETRY)
    _, _, heading = camera_pose(START[0], START[1], GEOMETRY)
    return marker, heading + math.pi + math.radians(rotation_deg)


def follow(tracker, marker, normal_angle, steps=200):
    """로봇이 명령을 바로 따라간다고 보고 START 자세에서 추종을 진행한다.

    반환: (마지막 관절각, 실제 정면 각도 오차 [rad], 한 주기에 목표가 옮겨진 최대 크기 [rad])
    """
    q = list(START)
    largest_goal_change = 0.0
    for i in range(steps):
        now = i * 0.05
        tracker.update_state(q[0], q[1], 0.0, 0.0, now)
        x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
        _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
        beta = heading + math.pi - normal_angle
        tracker.update_marker(
            x_cam, z_cam, (math.cos(beta / 2), 0.0, -math.sin(beta / 2), 0.0), now)
        goal_before = None if tracker.q_goal is None else tracker.q_goal.copy()
        command = tracker.step(now, 0.05)
        if goal_before is not None:
            largest_goal_change = max(
                largest_goal_change, float(np.max(np.abs(tracker.q_goal - goal_before))))
        q = [float(command[0]), float(command[1])]
    _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
    return q, wrap_angle(heading - (normal_angle + math.pi)), largest_goal_change


def test_no_command_before_robot_state():
    tracker = Tracker()
    tracker.update_marker(0.0, 0.3, FACING, 0.0)
    assert tracker.step(0.0, 0.05) is None


def test_no_command_without_marker():
    tracker = Tracker()
    tracker.update_state(0.1, 0.2, 0.0, 0.0, 0.0)
    assert tracker.step(0.0, 0.05) is None
    assert not tracker.tracking


def test_joint_angle_is_continuous_across_pi():
    tracker = Tracker()
    tracker.update_state(3.10, 0.0, 0.0, 0.0, 0.0)
    tracker.update_state(-3.10, 0.0, 0.0, 0.0, 0.1)   # 실제로는 +0.083 rad 움직인 것
    assert tracker.q[0] == pytest.approx(3.10 + (2.0 * math.pi - 6.20))


def test_marker_ahead_starts_tracking():
    tracker = Tracker()
    tracker.update_state(0.0, 0.0, 0.0, 0.0, 0.0)
    tracker.update_marker(-0.05, 0.25, FACING, 0.0)
    command = tracker.step(0.0, 0.05)
    assert tracker.tracking
    assert command is not None
    # 목표 자세에서는 마커가 영상 중앙에 더 가까워야 한다.
    assert abs(tracker.center) < abs(math.atan2(-0.05, 0.25))


def test_without_facing_camera_turns_toward_marker():
    tracker = Tracker(config=TrackerConfig(facing_weight=0.0))
    tracker.update_state(0.0, 0.0, 0.0, 0.0, 0.0)
    tracker.update_marker(-0.05, 0.25, FACING, 0.0)
    tracker.step(0.0, 0.05)
    # 마커가 영상 왼쪽에 있으므로 카메라가 왼쪽(반시계 방향)으로 돌아야 한다.
    assert tracker.q_goal[0] + tracker.q_goal[1] > 0.0
    assert tracker.center == pytest.approx(0.0, abs=math.radians(0.5))


def test_without_facing_marker_is_centered_at_desired_distance():
    tracker = Tracker(config=TrackerConfig(facing_weight=0.0))
    marker, normal_angle = place_marker(0.35, -20.0)
    follow(tracker, marker, normal_angle)
    assert tracker.center == pytest.approx(0.0, abs=math.radians(0.5))
    assert tracker.distance == pytest.approx(0.30, abs=0.005)
    assert tracker.psi is None   # 정면 각도는 비용에 넣지 않았다.


def test_facing_turns_camera_to_front_of_rotated_marker():
    marker, normal_angle = place_marker(0.30, -20.0)
    centered = Tracker(config=TrackerConfig(facing_weight=0.0))
    _, error_centered, _ = follow(centered, marker, normal_angle)
    assert abs(error_centered) == pytest.approx(math.radians(20.0), abs=math.radians(1.0))

    tracker = Tracker()
    _, error_facing, _ = follow(tracker, marker, normal_angle)
    assert abs(error_facing) < math.radians(3.0)
    assert tracker.psi == pytest.approx(error_facing, abs=math.radians(1.0))
    assert abs(tracker.center) < math.radians(3.0)


def test_marker_stays_inside_center_limit():
    tracker = Tracker()
    marker, normal_angle = place_marker(0.30, 40.0)
    _, error_facing, _ = follow(tracker, marker, normal_angle)
    # 정면을 다 맞추지 못해도 마커를 영상 중앙 한계 밖으로 내보내지 않는다.
    assert abs(error_facing) < math.radians(40.0)
    assert abs(tracker.center) < tracker.config.center_limit + math.radians(1.0)


def test_elbow_direction_is_kept_and_goal_moves_gradually():
    tracker = Tracker()
    marker, normal_angle = place_marker(0.30, -40.0)
    q, _, largest_goal_change = follow(tracker, marker, normal_angle)
    elbow_start = virtual_elbow(marker, START[0], GEOMETRY.link1_length)
    elbow_end = virtual_elbow(marker, q[0], GEOMETRY.link1_length)
    assert elbow_start > 0.0 and elbow_end > 0.0
    assert largest_goal_change < 0.5


def test_marker_out_of_reach_stays_near_center():
    tracker = Tracker()
    marker, normal_angle = place_marker(0.75, 0.0)
    follow(tracker, marker, normal_angle)
    assert tracker.tracking
    assert abs(tracker.center) < math.radians(5.0)
    assert tracker.distance > 0.60   # 팔이 닿는 한도까지만 다가간다.


def test_camera_backs_away_from_close_marker():
    tracker = Tracker()
    marker, normal_angle = place_marker(0.10, 0.0)
    follow(tracker, marker, normal_angle)
    assert tracker.distance > tracker.config.distance_min
    assert tracker.distance == pytest.approx(0.30, abs=0.06)


def test_marker_timeout_stops_once_then_goes_quiet():
    tracker = Tracker()
    tracker.update_state(0.0, 0.0, 0.0, 0.0, 0.0)
    tracker.update_marker(-0.05, 0.25, FACING, 0.0)
    assert tracker.step(0.0, 0.05) is not None
    # 마커가 끊긴 채로 marker_timeout을 넘기면 현재 위치로 정지 명령을 한 번 보낸다.
    tracker.update_state(0.02, 0.03, 0.0, 0.0, 0.55)
    stop = tracker.step(0.6, 0.05)
    assert not tracker.tracking
    assert stop == pytest.approx([0.02, 0.03])
    assert tracker.step(0.65, 0.05) is None


def test_stale_robot_state_stops_commands():
    tracker = Tracker()
    tracker.update_state(0.0, 0.0, 0.0, 0.0, 0.0)
    tracker.update_marker(0.0, 0.3, FACING, 0.9)
    assert tracker.step(1.0, 0.05) is None   # 로봇 상태가 1초 전 값이라 명령을 보내지 않는다.
