"""Tracker의 입력 처리, 목표 자세 계산, 정지 동작 검증."""
import math

import numpy as np
import pytest
from twolink_kinematics.arm_model import (
    ArmGeometry, aim_geometry, base_to_camera, camera_pose, camera_to_base, wrap_angle)
from twolink_kinematics.ik import camera_ik_all, virtual_elbow
from twolink_kinematics.tracker import Tracker, TrackerConfig

FACING = (1.0, 0.0, 0.0, 0.0)   # 카메라를 정면으로 보는 마커의 자세
GEOMETRY = ArmGeometry()
AIM = aim_geometry(GEOMETRY)    # 정렬 기준점(link2 끝점)에서 본 값을 계산할 때 쓰는 치수
START = (0.3, 1.2)              # 추종을 시작하는 관절각 [rad]
HALF_FOV = math.radians(34.0)   # 카메라 수평 화각의 절반 [rad]
# 위치 잡기 단계를 끈 설정. 허용 오차 안에서만 정면을 맞추는 동작을 확인할 때 쓴다.
NO_REPOSITION = TrackerConfig(reposition_enter=math.pi)


def place_marker(distance, rotation_deg):
    """START 자세의 정렬 기준점 정면 distance [m]에 마커를 두고 수직축으로 rotation_deg만큼 돌린다.

    반환: (마커의 base 좌표, 마커 법선의 base 수평면 각도 [rad])
    """
    marker = camera_to_base(START[0], START[1], 0.0, distance, AIM)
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


def follow_around_base(tracker, radius, sweep_deg, seconds, elbow=1):
    """받침 근처의 마커를 팔을 접은 자세로 보다가, 마커가 받침 둘레로 움직이는 동안 추종을 진행한다.

    마커는 받침에서 radius [m] 떨어져 받침을 보고 있다가, 방향을 유지한 채 받침 둘레로 sweep_deg만큼
    seconds [s] 동안 움직인다. 마커는 화각 안에 있을 때만 보이고, 로봇은 명령을 바로 따라간다.
    elbow는 시작 자세의 팔꿈치 방향이다.
    반환: (매 주기의 관절각, 마커를 못 본 주기의 수, 마커의 마지막 base 좌표)
    """
    angle_start = math.radians(90.0)
    marker = (radius * math.cos(angle_start), radius * math.sin(angle_start))
    solutions, _, _ = camera_ik_all(np.array(marker), 0.30, AIM, margin=math.radians(8.0))
    q = [float(v) for v in solutions[0 if elbow > 0 else 1]]
    history, unseen = [list(q)], 0
    moving_steps = max(int(round(seconds / 0.05)), 1)
    for i in range(40 + moving_steps + 100):   # 2초 동안 자리를 잡고, 마커가 움직이고, 5초 동안 따라잡는다.
        now = i * 0.05
        angle = angle_start + math.radians(sweep_deg) * min(max(i - 39, 0) / moving_steps, 1.0)
        marker = (radius * math.cos(angle), radius * math.sin(angle))
        tracker.update_state(q[0], q[1], 0.0, 0.0, now)
        x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
        if z_cam > 0.05 and abs(math.atan2(x_cam, z_cam)) < HALF_FOV:
            _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
            beta = heading - angle_start   # 마커 법선은 처음 위치에서 받침을 향하는 방향이다.
            tracker.update_marker(
                x_cam, z_cam, (math.cos(beta / 2), 0.0, -math.sin(beta / 2), 0.0), now)
        else:
            unseen += 1
        command = tracker.step(now, 0.05)
        if command is not None:
            q = [float(command[0]), float(command[1])]
        history.append(list(q))
    return np.array(history), unseen, marker


def assert_within_tolerances(tracker, margin=0.005):
    """목표 자세가 정렬 기준선과 목표 거리의 허용 오차를 지키는지 확인한다."""
    cfg = tracker.config
    off_centerline = abs(tracker.distance * math.sin(tracker.center))
    assert off_centerline < cfg.centerline_tolerance + margin
    assert abs(tracker.distance - cfg.desired_distance) < cfg.distance_tolerance + margin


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
    # 목표 자세에서는 마커가 정렬 기준선에 더 가까워야 한다.
    marker = camera_to_base(0.0, 0.0, -0.05, 0.25, GEOMETRY)
    x_aim, z_aim = base_to_camera(0.0, 0.0, marker[0], marker[1], AIM)
    assert abs(tracker.center) < abs(math.atan2(x_aim, z_aim))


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


def test_link_end_points_at_marker_instead_of_lens():
    tracker = Tracker(config=TrackerConfig(facing_weight=0.0))
    marker, normal_angle = place_marker(0.35, 0.0)
    q, _, _ = follow(tracker, marker, normal_angle)
    # 정렬 기준점(link2 끝점)에서 보면 마커가 정면 0.30 m에 있다.
    x_aim, z_aim = base_to_camera(q[0], q[1], marker[0], marker[1], AIM)
    assert x_aim == pytest.approx(0.0, abs=0.002)
    assert z_aim == pytest.approx(0.30, abs=0.005)
    # 렌즈에서 보면 렌즈가 기준점에서 치우친 만큼 마커가 옆과 앞으로 옮겨져 보인다.
    x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
    assert x_cam == pytest.approx(GEOMETRY.camera_y - GEOMETRY.aim_y, abs=0.002)
    assert z_cam == pytest.approx(0.30 - (GEOMETRY.camera_x - GEOMETRY.aim_x), abs=0.005)


def test_facing_reduces_facing_error_within_tolerances():
    marker, normal_angle = place_marker(0.30, -20.0)
    centered = Tracker(config=TrackerConfig(facing_weight=0.0))
    _, error_centered, _ = follow(centered, marker, normal_angle)
    assert abs(error_centered) == pytest.approx(math.radians(20.0), abs=math.radians(1.0))

    tracker = Tracker()
    _, error_facing, _ = follow(tracker, marker, normal_angle)
    # 정면 각도 오차는 줄이되, 카메라 중심선과 목표 거리의 허용 오차는 넘지 않는다.
    assert abs(error_facing) < abs(error_centered) - math.radians(3.0)
    assert tracker.psi == pytest.approx(error_facing, abs=math.radians(1.0))
    assert_within_tolerances(tracker)


def test_tolerances_hold_for_strongly_rotated_marker_without_repositioning():
    tracker = Tracker(config=NO_REPOSITION)
    marker, normal_angle = place_marker(0.30, 40.0)
    _, error_facing, _ = follow(tracker, marker, normal_angle)
    # 위치 잡기 단계가 없으면 정면을 다 맞추지 못해도 허용 오차 밖으로 나가지 않는다.
    assert abs(error_facing) < math.radians(40.0)
    assert_within_tolerances(tracker)


def max_bearing_while_following(tracker, marker, normal_angle, steps=200):
    """follow와 같이 추종하면서 마커가 광축에서 가장 크게 벗어난 각도 [rad]도 함께 반환한다."""
    q = list(START)
    largest = 0.0
    for i in range(steps):
        now = i * 0.05
        tracker.update_state(q[0], q[1], 0.0, 0.0, now)
        x_cam, z_cam = base_to_camera(q[0], q[1], marker[0], marker[1], GEOMETRY)
        largest = max(largest, abs(math.atan2(x_cam, z_cam)) if z_cam > 0.0 else math.pi)
        _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
        beta = heading + math.pi - normal_angle
        tracker.update_marker(
            x_cam, z_cam, (math.cos(beta / 2), 0.0, -math.sin(beta / 2), 0.0), now)
        command = tracker.step(now, 0.05)
        q = [float(command[0]), float(command[1])]
    _, _, heading = camera_pose(q[0], q[1], GEOMETRY)
    return wrap_angle(heading - (normal_angle + math.pi)), largest


def test_repositioning_faces_strongly_rotated_marker_then_returns_to_distance():
    marker, normal_angle = place_marker(0.30, -40.0)
    _, error_without, _ = follow(Tracker(config=NO_REPOSITION), marker, normal_angle)
    tracker = Tracker()
    error_with, largest_bearing = max_bearing_while_following(tracker, marker, normal_angle)
    # 거리를 무시하고 위치를 잡으면 허용 오차 안에서보다 훨씬 정면에 가까워진다.
    assert abs(error_without) > math.radians(30.0)
    assert abs(error_with) < tracker.config.reposition_exit
    # 옮겨 가는 동안 마커가 화면 안에 있다.
    assert largest_bearing < HALF_FOV
    # 정면을 맞춘 뒤에는 목표 거리로 돌아온다.
    assert not tracker.repositioning and not tracker.returning
    assert_within_tolerances(tracker)


def test_repositioning_without_facing_pose_keeps_marker_centered():
    # 이 방향은 마커를 중앙에 둔 채 정면에서 볼 수 있는 자세가 작업 영역에 없다.
    marker, normal_angle = place_marker(0.30, 40.0)
    _, error_without, _ = follow(Tracker(config=NO_REPOSITION), marker, normal_angle)
    tracker = Tracker()
    error_with, largest_bearing = max_bearing_while_following(tracker, marker, normal_angle)
    assert abs(error_with) <= abs(error_without) + math.radians(1.0)
    assert largest_bearing < HALF_FOV
    assert tracker.tracking
    cfg = tracker.config
    # 거리는 자유지만 정렬 기준선의 허용 오차는 지킨다.
    assert abs(tracker.distance * math.sin(tracker.center)) < cfg.centerline_tolerance + 0.005
    assert cfg.distance_min <= tracker.distance <= cfg.distance_max


def test_wider_tolerances_allow_more_facing():
    marker, normal_angle = place_marker(0.30, -20.0)
    _, error_default, _ = follow(Tracker(), marker, normal_angle)
    wide = Tracker(config=TrackerConfig(centerline_tolerance=0.06, distance_tolerance=0.10))
    _, error_wide, _ = follow(wide, marker, normal_angle)
    assert abs(error_wide) < abs(error_default) - math.radians(3.0)
    assert_within_tolerances(wide)


def test_elbow_side_is_kept_away_from_fold_and_goal_moves_gradually():
    tracker = Tracker(config=NO_REPOSITION)
    marker, normal_angle = place_marker(0.30, -40.0)
    q, _, largest_goal_change = follow(tracker, marker, normal_angle)
    elbow_start = virtual_elbow(marker, START[0], GEOMETRY.link1_length)
    elbow_end = virtual_elbow(marker, q[0], GEOMETRY.link1_length)
    # 팔이 많이 펴져 있을 때는 반대쪽 팔꿈치 자세로 가는 동안 마커가 화면에서 벗어나므로 넘어가지 않는다.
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
    assert_within_tolerances(tracker)


def test_folded_arm_passes_through_fold_instead_of_sticking():
    tracker = Tracker()
    history, unseen, marker = follow_around_base(tracker, radius=0.27, sweep_deg=35.0, seconds=4.0)
    q_start, q_end = history[40], history[-1]
    # 접힌 상태에서 멈추지 않고, 반대쪽 팔꿈치 방향의 자세로 넘어가며 마커를 따라간다.
    assert math.sin(q_start[1]) * math.sin(q_end[1]) < 0.0
    assert unseen == 0
    assert_within_tolerances(tracker)


@pytest.mark.parametrize('elbow', [1, -1])
def test_fast_marker_near_base_does_not_swing_arm_around(elbow):
    tracker = Tracker()
    history, unseen, marker = follow_around_base(tracker, radius=0.26, sweep_deg=20.0, seconds=0.1,
                                                 elbow=elbow)
    # 마커를 놓치거나, 먼 길로 돌아가며 팔을 크게 휘두르지 않는다.
    assert unseen == 0
    assert float(np.ptp(history, axis=0).max()) < 1.5
    assert tracker.tracking
    assert_within_tolerances(tracker)


def test_close_marker_is_kept_at_farthest_reachable_distance():
    tracker = Tracker()
    history, unseen, marker = follow_around_base(tracker, radius=0.19, sweep_deg=35.0, seconds=4.0)
    # 팔을 끝까지 접어도 목표 거리에 못 미치므로, 벌릴 수 있는 가장 먼 거리(0.231 m)의 허용 오차 안에 둔다.
    reach = 0.19 + GEOMETRY.link1_length - GEOMETRY.aim_x
    assert unseen == 0
    assert reach - tracker.config.distance_tolerance - 0.005 < tracker.distance <= reach + 0.001
    assert abs(tracker.distance * math.sin(tracker.center)) < tracker.config.centerline_tolerance + 0.005


def test_lag_compensation_puts_command_ahead_within_max_lead():
    # 마커가 옆으로 치우쳐 있어 관절이 움직여야 하는 상황에서 같은 입력을 두 추종기에 준다.
    plain = Tracker(config=TrackerConfig())
    ahead = Tracker(config=TrackerConfig(lag_time=0.37))
    commands = []
    for tracker in (plain, ahead):
        tracker.update_state(START[0], START[1], 0.0, 0.0, 0.0)
        tracker.update_marker(0.10, 0.30, FACING, 0.0)
        commands.append(np.array(tracker.step(0.0, 0.05)))
    start = np.array(START)
    moved_plain, moved_ahead = commands[0] - start, commands[1] - start
    assert np.max(np.abs(moved_plain)) > 0.01
    # 보상한 명령은 같은 방향으로 더 멀리 가 있고, 실제 관절각보다 max_lead 넘게 앞서지 않는다.
    assert np.all(moved_ahead * moved_plain >= 0.0)
    assert np.max(np.abs(moved_ahead)) > np.max(np.abs(moved_plain))
    assert np.max(np.abs(moved_ahead)) <= ahead.config.max_lead + 1e-9
    # 내부 명령(q_cmd)은 보상하지 않은 추종기와 같다.
    assert ahead.q_cmd == pytest.approx(plain.q_cmd)


def test_lag_compensation_ends_at_same_pose():
    marker, normal = place_marker(0.30, 0.0)
    marker = (marker[0] + 0.05, marker[1] - 0.05)
    q_plain, _, _ = follow(Tracker(config=TrackerConfig()), marker, normal)
    q_ahead, _, _ = follow(Tracker(config=TrackerConfig(lag_time=0.37)), marker, normal)
    assert q_ahead == pytest.approx(q_plain, abs=0.02)


def test_predicted_joint_angle_follows_sent_commands_after_dead_time():
    tracker = Tracker(config=TrackerConfig(response_gain=5.0, response_dead_time=0.2))
    tracker.update_state(0.0, 0.0, 0.0, 0.0, 0.0)
    tracker.send(0.0, np.array([1.0, -1.0]))
    # 무반응 시간 동안은 그대로이고, 그 뒤에는 1차 지연으로 명령에 다가간다.
    assert tracker.predict_q(0.2) == pytest.approx([0.0, 0.0])
    expected = 1.0 - math.exp(-5.0 * 0.2)
    assert tracker.predict_q(0.4) == pytest.approx([expected, -expected], abs=1e-6)


def test_state_delay_keeps_marker_fixed_while_arm_moves():
    marker, _ = place_marker(0.30, 0.0)
    positions = {}
    for delay in (0.0, 0.08):
        tracker = Tracker(config=TrackerConfig(state_delay=delay))
        tracker.update_state(START[0], START[1], 0.0, 0.0, 0.0)
        tracker.send(-0.3, np.array([START[0] + 0.6, START[1] - 0.6]))   # 팔이 움직이는 중이다.
        # 영상에는 0.13초 뒤에 보고될 관절각에서 본 마커가 찍힌다.
        q_image = Tracker.predict_q(tracker, 0.05 + 0.08)
        x_cam, z_cam = base_to_camera(q_image[0], q_image[1], marker[0], marker[1], GEOMETRY)
        tracker.update_marker(x_cam, z_cam, FACING, 0.05)
        positions[delay] = tracker.p_marker
    assert positions[0.08] == pytest.approx(marker, abs=1e-6)
    assert np.linalg.norm(positions[0.0] - np.array(marker)) > 0.01


def test_negative_state_delay_interpolates_between_last_two_states():
    tracker = Tracker(config=TrackerConfig(state_delay=-0.03))
    tracker.update_state(0.0, 1.0, 0.0, 0.0, 0.0)
    tracker.update_state(0.2, 0.8, 0.0, 0.0, 0.1)
    # 마지막 상태보다 앞선 순간은 두 상태 사이를 보간하고, 직전 상태보다도 앞이면 직전 상태를 쓴다.
    assert tracker.state_at(0.05) == pytest.approx([0.1, 0.9])
    assert tracker.state_at(-0.5) == pytest.approx([0.0, 1.0])
    # 마지막 상태보다 뒤인 순간은 예측한다 (보낸 명령이 없으면 그대로다).
    assert tracker.state_at(0.12) == pytest.approx([0.2, 0.8])
    # 마커를 받으면 영상 시각(0.11 - 0.03 = 0.08)의 관절각으로 base 좌표를 계산한다.
    marker = camera_to_base(0.16, 0.84, 0.0, 0.30, GEOMETRY)
    tracker.update_marker(0.0, 0.30, FACING, 0.11)
    assert tracker.p_marker == pytest.approx(marker, abs=1e-6)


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
