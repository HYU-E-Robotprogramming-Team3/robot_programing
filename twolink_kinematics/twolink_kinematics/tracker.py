"""마커 관측값과 로봇 상태로 관절 목표를 계산하는 추종 로직.

ROS에 의존하지 않는 순수 계산 모듈이다. 시각은 모두 호출하는 쪽에서 넘겨받는다.

동작 순서
1. 카메라 측정값과 현재 관절각으로 마커의 base 좌표를 구하고 필터를 건다.
2. 마커를 영상 중앙에 두는 자세 중에서, 목표 거리와 마커 정면 각도를 함께 고려해 거리를 고른다.
3. 역기구학으로 목표 관절각을 구한다.
4. 속도 제한을 두고 목표 관절각 쪽으로 명령을 옮긴다.
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from twolink_kinematics.arm_model import (
    ArmGeometry, camera_pose, camera_to_base, marker_normal_in_camera, wrap_angle)
from twolink_kinematics.ik import camera_ik_all, near, pick_branch, virtual_elbow


@dataclass
class TrackerConfig:
    """추종 로직의 설정값."""

    desired_distance: float = 0.30   # 마커와 유지할 거리 [m]
    distance_min: float = 0.15       # 고를 수 있는 거리 범위 [m]
    distance_max: float = 0.60
    distance_rate: float = 0.4       # 거리 목표를 옮기는 속도 [m/s]
    # 거리와 정면 각도 psi의 절충 비용 J = (dD / distance_scale)^2 + facing_weight * (psi / facing_scale)^2
    facing_weight: float = 1.0       # 0이면 거리만 맞춘다.
    distance_scale: float = 0.05     # [m]
    facing_scale: float = math.radians(10.0)   # [rad]
    facing_timeout: float = 0.5      # 마커 법선을 이 시간 안에 봤을 때만 정면 각도를 고려 [s]
    # 마커 추정 필터 (1이면 필터 없음). 좌우 방향은 빠르게, 거리는 천천히 반영한다.
    filter_direction: float = 0.7
    filter_distance: float = 0.25
    filter_facing: float = 0.3
    gain: float = 10.0               # 목표 관절각 추종 게인 [1/s]
    max_joint_vel: float = 3.0       # 관절 최대 속도 [rad/s]
    deadband: float = 0.008          # 이보다 작은 관절각 오차는 무시 [rad]
    max_lead: float = 0.8            # 명령이 실제 관절각보다 앞설 수 있는 최대값 [rad]
    marker_timeout: float = 0.5      # 마커를 이 시간 동안 못 보면 정지 [s]
    state_timeout: float = 0.5       # 로봇 상태가 이 시간 동안 없으면 명령 중단 [s]
    # Joint angles at the image capture time (MarkerObservation header.stamp).
    state_latency: float = 0.03      # robot_state arrives this long after it was measured [s]
    max_extrapolation: float = 0.15  # how far past the newest joint sample to extrapolate [s]
    history_length: float = 2.0      # joint history kept for the stamp lookup [s]


class Tracker:
    """마커 추종 계산기. update_state, update_marker로 입력을 넣고 step으로 명령을 얻는다."""

    def __init__(self, geometry=None, config=None):
        self.geometry = geometry or ArmGeometry()
        self.config = config or TrackerConfig()

        self.q = None             # 연속 관절각 (+-pi에서 끊기지 않게 이어 붙인 값)
        self.q_raw_prev = None    # 로봇이 보고한 직전 관절각
        self.qvel = np.zeros(2)
        self.q_time = None
        self.q_hist = deque()     # (measurement time on the stamp clock, continuous q, qvel)

        self.p_marker = None      # 필터를 거친 마커의 base 좌표
        self.marker_range = None  # 필터를 거친 카메라와 마커 사이 거리 [m]
        self.marker_time = None
        self.normal_angle = None  # 마커 법선의 base 수평면 각도 (필터를 거친 값)
        self.normal_time = None

        self.tracking = False
        self.branch = 1           # 사용 중인 팔꿈치 해 (+1 또는 -1)
        self.distance = None      # 지금 역기구학에 쓰는 거리 목표 [m]
        self.psi = None           # 목표 자세의 정면 각도 오차 [rad]
        self.q_goal = None        # 역기구학으로 구한 목표 관절각
        self.q_cmd = None         # 로봇에 보내는 관절 명령

    # ---------------- 입력 ----------------
    def update_state(self, q1, q2, qvel1, qvel2, now, stamp=None):
        """로봇이 보고한 관절각과 각속도를 반영한다.

        stamp: receive time on the same clock as the marker stamps (ROS time) [s].
        When given, the sample is stored so update_marker can look up q at the image time.
        """
        q_raw = np.array([q1, q2], dtype=float)
        if not np.all(np.isfinite(q_raw)):
            return
        if self.q is None:
            self.q = q_raw.copy()
        else:
            # +-pi에서 잘린 측정값을 이어 붙인다 (3.10 -> -3.10 이면 +0.08로 본다).
            self.q = self.q + np.array([wrap_angle(q_raw[0] - self.q_raw_prev[0]),
                                        wrap_angle(q_raw[1] - self.q_raw_prev[1])])
        self.q_raw_prev = q_raw
        qvel = np.array([qvel1, qvel2], dtype=float)
        self.qvel = qvel if np.all(np.isfinite(qvel)) else np.zeros(2)
        self.q_time = now
        if stamp is not None:
            t = stamp - self.config.state_latency          # estimated measurement time
            if self.q_hist and t <= self.q_hist[-1][0]:
                self.q_hist.clear()                         # clock jumped back: start over
            self.q_hist.append((t, self.q.copy(), self.qvel.copy()))
            while self.q_hist[0][0] < t - self.config.history_length:
                self.q_hist.popleft()

    def q_at(self, t):
        """Joint angles at time t (stamp clock).

        Between samples: linear interpolation of the continuous angles.
        After the newest sample: extrapolate with its velocity, at most max_extrapolation.
        No usable history (t is None, too few samples, t older than the history): latest q.
        """
        if t is None or len(self.q_hist) < 2 or t < self.q_hist[0][0]:
            return self.q
        t_new, q_new, v_new = self.q_hist[-1]
        if t >= t_new:
            return q_new + v_new * min(t - t_new, self.config.max_extrapolation)
        ts = np.array([h[0] for h in self.q_hist])
        qs = np.array([h[1] for h in self.q_hist])
        return np.array([np.interp(t, ts, qs[:, 0]), np.interp(t, ts, qs[:, 1])])

    def update_marker(self, x_cam, z_cam, quaternion, now, stamp=None):
        """마커를 찾은 프레임의 관측값(카메라 좌표계)을 반영한다.

        stamp: image capture time (ROS time) [s]. When given, the camera pose comes from the
        joint angles at that moment (q_at) instead of the latest robot_state.
        """
        if self.q is None or not (math.isfinite(x_cam) and math.isfinite(z_cam)) or z_cam <= 0.0:
            return
        q_img = self.q_at(stamp)
        cam_x, cam_y, heading = camera_pose(q_img[0], q_img[1], self.geometry)
        origin = np.array([cam_x, cam_y])
        p_new = np.array(camera_to_base(q_img[0], q_img[1], x_cam, z_cam, self.geometry))

        if self.p_marker is None or not self.tracking or not self.marker_fresh(now):
            # 다시 보이기 시작하면 이전 위치를 버리고 필터를 새로 시작한다.
            self.p_marker = p_new
            self.marker_range = z_cam
        else:
            # 변화량을 시선 방향(거리)과 그에 수직인 방향(좌우)으로 나눠 다른 비율로 반영한다.
            line_of_sight = p_new - origin
            line_of_sight /= max(float(np.linalg.norm(line_of_sight)), 1e-6)
            delta = p_new - self.p_marker
            along = float(delta @ line_of_sight) * line_of_sight
            across = delta - along
            self.p_marker = (self.p_marker + self.config.filter_direction * across
                             + self.config.filter_distance * along)
            self.marker_range += self.config.filter_distance * (z_cam - self.marker_range)
        self.marker_time = now

        # 마커 법선. 카메라를 향하는 정도가 약하면 뒤집힌 해이거나 너무 비스듬한 것이라 무시한다.
        normal_x, normal_z = marker_normal_in_camera(*quaternion)
        if normal_z < -0.2:
            angle = wrap_angle(heading + math.atan2(-normal_x, normal_z))
            if self.normal_angle is None or now - self.normal_time > self.config.facing_timeout:
                self.normal_angle = angle
            else:
                self.normal_angle = wrap_angle(
                    self.normal_angle
                    + self.config.filter_facing * wrap_angle(angle - self.normal_angle))
            self.normal_time = now

    # ---------------- 계산 ----------------
    def marker_fresh(self, now):
        """마커를 마지막으로 본 지 marker_timeout 이내인지 확인한다."""
        return self.marker_time is not None and now - self.marker_time < self.config.marker_timeout

    def estimate_q(self, now):
        """마지막 측정값과 각속도로 지금 이 순간의 관절각을 추정한다."""
        age = min(now - self.q_time, 0.15)
        return self.q + self.qvel * age

    def choose_distance(self, now):
        """마커를 중앙에 두는 자세들 중에서 거리와 정면 각도의 절충 비용이 가장 작은 거리를 고른다.

        반환: (거리, 그 자세의 정면 각도 오차 psi). 법선을 모르면 psi는 None이다.
        """
        cfg = self.config
        facing_known = (cfg.facing_weight > 0.0 and self.normal_angle is not None
                        and now - self.normal_time < cfg.facing_timeout)
        if not facing_known:
            return cfg.desired_distance, None
        want = self.normal_angle + math.pi   # 광축이 향해야 할 방향 (법선의 반대)
        best = None
        steps = int(round((cfg.distance_max - cfg.distance_min) / 0.01))
        for i in range(steps + 1):
            distance = cfg.distance_min + 0.01 * i
            solutions, _, reachable = camera_ik_all(self.p_marker, distance, self.geometry)
            if not reachable:
                continue
            q = pick_branch(solutions, self.branch)
            psi = wrap_angle(q[0] + q[1] + self.geometry.camera_yaw - want)
            cost = (((distance - cfg.desired_distance) / cfg.distance_scale) ** 2
                    + cfg.facing_weight * (psi / cfg.facing_scale) ** 2)
            if best is None or cost < best[0]:
                best = (cost, distance, psi)
        if best is None:
            return cfg.desired_distance, None
        return best[1], best[2]

    def solve(self, distance):
        """마커를 중앙, 거리 distance에 두는 관절각. 닿지 않으면 닿는 거리 중 가장 가까운 것을 쓴다.

        반환: (목표 관절각, 실제 거리)
        """
        cfg = self.config
        steps = int(round((cfg.distance_max - cfg.distance_min) / 0.01))
        grid = [cfg.distance_min + 0.01 * i for i in range(steps + 1)]
        for candidate in [distance] + sorted(grid, key=lambda d: abs(d - distance)):
            solutions, actual, reachable = camera_ik_all(self.p_marker, candidate, self.geometry)
            if reachable:
                return near(pick_branch(solutions, self.branch), self.q_cmd), actual
        solutions, actual, _ = camera_ik_all(self.p_marker, distance, self.geometry)
        return near(pick_branch(solutions, self.branch), self.q_cmd), actual

    def step(self, now, dt):
        """한 제어 주기를 진행한다.

        반환: 로봇에 보낼 관절 명령 [q1des, q2des]. 보낼 명령이 없으면 None.
        마커를 놓치면 정지 명령을 한 번만 반환하고, 그 뒤에는 None을 반환한다.
        """
        cfg = self.config
        if self.q is None or now - self.q_time > cfg.state_timeout:
            return None
        if self.q_cmd is None:
            self.q_cmd = self.q.copy()

        if self.p_marker is None or not self.marker_fresh(now):
            if not self.tracking:
                return None
            # 추종을 멈추고 지금 위치에 정지시킨다.
            self.tracking = False
            self.q_cmd = self.estimate_q(now)
            return self.q_cmd

        if not self.tracking:
            self.tracking = True
            self.q_cmd = self.estimate_q(now)
            self.distance = self.marker_range   # 지금 거리에서 시작해 방향부터 맞춘다.
            # 지금 자세의 팔꿈치 방향을 그대로 쓴다 (반대 해로 가며 팔을 크게 휘두르지 않게).
            elbow = virtual_elbow(self.p_marker, self.q_cmd[0], self.geometry.link1_length)
            self.branch = 1 if elbow >= 0.0 else -1

        # 거리 목표를 천천히 옮긴다. 역기구학 해는 매 순간 마커를 중앙에 두므로 방향이 먼저 맞는다.
        target, self.psi = self.choose_distance(now)
        max_change = cfg.distance_rate * dt
        self.distance += float(np.clip(target - self.distance, -max_change, max_change))
        self.q_goal, self.distance = self.solve(self.distance)

        # 속도 제한을 두고 목표 관절각 쪽으로 옮긴다.
        error = self.q_goal - self.q_cmd
        error[np.abs(error) < cfg.deadband] = 0.0
        q_dot = cfg.gain * error
        peak = float(np.max(np.abs(q_dot)))
        if peak > cfg.max_joint_vel:
            q_dot *= cfg.max_joint_vel / peak
        q_new = self.q_cmd + q_dot * dt
        # 명령이 실제 위치보다 max_lead 이상 앞서지 않게 한다 (정지할 때 덜 미끄러진다).
        q_est = self.estimate_q(now)
        self.q_cmd = q_est + np.clip(q_new - q_est, -cfg.max_lead, cfg.max_lead)
        return self.q_cmd
