"""Tracker의 입력 처리와 정지 동작 검증."""
import math

import pytest
from twolink_kinematics.tracker import Tracker

FACING = (1.0, 0.0, 0.0, 0.0)   # 카메라를 정면으로 보는 마커의 자세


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
    # 마커가 영상 왼쪽에 있으므로 카메라가 왼쪽(반시계 방향)으로 돌아야 한다.
    assert tracker.q_goal[0] + tracker.q_goal[1] > 0.0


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
