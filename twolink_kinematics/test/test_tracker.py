"""tracker의 임시 제어 규칙 검증."""
import math

import pytest
from twolink_kinematics.tracker import compute_joint_target, marker_bearing


def test_bearing_sign():
    assert marker_bearing(0.0, 0.3) == pytest.approx(0.0)
    assert marker_bearing(-0.1, 0.3) > 0.0  # 영상 왼쪽에 있으면 양수
    assert marker_bearing(0.1, 0.3) < 0.0


def test_centered_marker_keeps_pose():
    assert compute_joint_target(0.2, -0.4, 0.0, 0.3) == pytest.approx((0.2, -0.4))


def test_turns_toward_marker_and_holds_joint1():
    q1des, q2des = compute_joint_target(0.2, 0.0, -0.1, 0.3, gain=1.0, max_step=1.0)
    assert q1des == pytest.approx(0.2)
    assert q2des == pytest.approx(math.atan2(0.1, 0.3))


def test_step_is_limited():
    _, q2des = compute_joint_target(0.0, 0.0, -1.0, 0.1, gain=1.0, max_step=0.2)
    assert q2des == pytest.approx(0.2)
    _, q2des = compute_joint_target(0.0, 0.0, 1.0, 0.1, gain=1.0, max_step=0.2)
    assert q2des == pytest.approx(-0.2)
