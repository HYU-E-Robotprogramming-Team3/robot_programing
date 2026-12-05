"""Joint angles at the image capture time (Tracker.q_at, update_marker stamp)."""
import math

import numpy as np
import pytest
from twolink_kinematics.arm_model import base_to_camera, camera_to_base
from twolink_kinematics.tracker import Tracker, TrackerConfig

FACING = (1.0, 0.0, 0.0, 0.0)


def make_tracker(**kwargs):
    return Tracker(config=TrackerConfig(state_latency=0.0, **kwargs))


def test_interpolates_between_samples():
    tracker = make_tracker()
    tracker.update_state(0.50, 1.00, 1.0, 0.0, 0.0, stamp=10.00)
    tracker.update_state(0.60, 1.00, 1.0, 0.0, 0.1, stamp=10.10)
    tracker.update_state(0.70, 1.00, 1.0, 0.0, 0.2, stamp=10.20)
    assert tracker.q_at(10.13)[0] == pytest.approx(0.63)
    assert tracker.q_at(10.13)[1] == pytest.approx(1.00)


def test_extrapolates_past_newest_sample_with_limit():
    tracker = make_tracker(max_extrapolation=0.15)
    tracker.update_state(0.50, 0.0, 1.0, 0.0, 0.0, stamp=10.0)
    tracker.update_state(0.60, 0.0, 1.0, 0.0, 0.1, stamp=10.1)
    assert tracker.q_at(10.13)[0] == pytest.approx(0.63)
    assert tracker.q_at(11.00)[0] == pytest.approx(0.60 + 0.15)   # capped


def test_state_latency_shifts_sample_times():
    tracker = Tracker(config=TrackerConfig(state_latency=0.03))
    tracker.update_state(0.50, 0.0, 1.0, 0.0, 0.0, stamp=10.03)   # measured at 10.00
    tracker.update_state(0.60, 0.0, 1.0, 0.0, 0.1, stamp=10.13)   # measured at 10.10
    assert tracker.q_at(10.05)[0] == pytest.approx(0.55)


def test_interpolation_across_pi_uses_continuous_angle():
    tracker = make_tracker()
    tracker.update_state(3.10, 0.0, 0.0, 0.0, 0.0, stamp=10.0)
    tracker.update_state(-3.10, 0.0, 0.0, 0.0, 0.1, stamp=10.1)   # moved +0.083 rad
    q = tracker.q_at(10.05)[0]
    assert q == pytest.approx(3.10 + (2.0 * math.pi - 6.20) / 2.0)
    assert abs(q) > 3.0   # not the 0 rad you get from interpolating the wrapped values


def test_falls_back_to_latest_q_without_history():
    tracker = make_tracker()
    tracker.update_state(0.5, 0.2, 0.0, 0.0, 0.0)                 # no stamp
    assert np.allclose(tracker.q_at(10.0), [0.5, 0.2])
    assert np.allclose(tracker.q_at(None), [0.5, 0.2])
    tracker.update_state(0.6, 0.2, 0.0, 0.0, 0.1, stamp=10.0)
    tracker.update_state(0.7, 0.2, 0.0, 0.0, 0.2, stamp=10.1)
    assert np.allclose(tracker.q_at(5.0), [0.7, 0.2])            # older than the history


def test_history_is_bounded():
    tracker = make_tracker(history_length=1.0)
    for i in range(100):
        tracker.update_state(0.01 * i, 0.0, 0.0, 0.0, 0.1 * i, stamp=0.1 * i)
    assert tracker.q_hist[-1][0] - tracker.q_hist[0][0] <= 1.0 + 1e-9


def q_moving(t):
    return np.array([-0.7 + 1.5 * (t - 10.0), 0.5])              # q1 turns at 1.5 rad/s


def test_static_marker_seen_while_arm_moves():
    """Marker fixed in the base frame, arm moving: the stamp gives the true marker position."""
    p_true = np.array([0.40, 0.05])
    tracker = make_tracker(filter_direction=1.0, filter_distance=1.0)
    for k in range(4):
        t = 10.0 + 0.1 * k
        tracker.update_state(*q_moving(t), 1.5, 0.0, t, stamp=t)
    t_img = 10.27                                                # between samples 10.2 and 10.3
    q = q_moving(t_img)
    x_cam, z_cam = base_to_camera(q[0], q[1], *p_true, tracker.geometry)
    assert z_cam > 0.2                                           # marker in front of the camera
    tracker.update_marker(x_cam, z_cam, FACING, t_img, stamp=t_img)
    assert tracker.p_marker is not None
    assert np.allclose(tracker.p_marker, p_true, atol=1e-6)
    # Old behaviour (latest q, sampled 30 ms after the image) is off by centimetres.
    old = np.array(camera_to_base(*tracker.q, x_cam, z_cam, tracker.geometry))
    assert np.linalg.norm(old - p_true) > 0.01
