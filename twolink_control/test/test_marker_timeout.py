"""마커를 놓쳤을 때: marker_timeout 동안은 마지막 위치로 계속 추종, 넘으면 정지. ROS 노드 없이 검증."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from std_msgs.msg import Bool

from twolink_control.visual_servo import VisualServoNode


def make(lost_frames=0, marker_timeout=0.5, last_seen=0.0, missed=0):
    node = SimpleNamespace(lost_frames=lost_frames, marker_timeout=marker_timeout,
                           p_marker=np.array([0.3, 0.0]), marker_time=last_seen,
                           missed=missed, tracking=True, stop_now=Mock())
    return node


def test_missed_frames_do_not_stop_immediately():
    node = make()
    for _ in range(10):  # 10 프레임 연속 놓쳐도 detected 콜백에서는 멈추지 않음
        VisualServoNode.detected_callback(node, Bool(data=False))
    node.stop_now.assert_not_called()
    assert node.missed == 10
    VisualServoNode.detected_callback(node, Bool(data=True))
    assert node.missed == 0


def test_keeps_tracking_within_timeout_and_stops_after():
    node = make(last_seen=100.0, missed=5)
    assert VisualServoNode.marker_fresh(node, 100.3)        # 0.3 s 전에 봄 → 계속
    assert not VisualServoNode.marker_fresh(node, 100.6)    # 0.6 s → 정지 대상


def test_no_marker_yet_is_not_fresh():
    node = make()
    node.p_marker = None
    assert not VisualServoNode.marker_fresh(node, 0.0)


def test_legacy_lost_frames_still_stops_immediately():
    node = make(lost_frames=1, last_seen=100.0)
    VisualServoNode.detected_callback(node, Bool(data=False))
    node.stop_now.assert_called_once()
    assert not VisualServoNode.marker_fresh(node, 100.05)
