"""마커 관측값과 로봇 상태로 관절 목표를 계산하는 추종 로직.

ROS에 의존하지 않는 순수 계산 모듈이다. 시각은 모두 호출하는 쪽에서 넘겨받는다.

동작 순서
1. 카메라 측정값과 현재 관절각으로 마커의 base 좌표를 구하고 필터를 건다.
2. 추종을 시작할 때는 마커를 영상 중앙에 두는 역기구학 해를 목표 자세로 삼는다.
3. 매 주기 목표 자세를 영상 중앙, 거리, 마커 정면 각도의 절충 비용이 줄어드는 쪽으로 옮긴다.
   관절이 2개라 세 조건을 모두 맞출 수 없으므로, 마커가 영상 중앙에서 조금 벗어나는 것을 허용한다.
   팔꿈치 방향은 추종을 시작할 때의 방향을 유지한다.
4. 속도 제한을 두고 목표 관절각 쪽으로 명령을 옮긴다.
"""
import math
from dataclasses import dataclass

import numpy as np

from twolink_kinematics.arm_model import (
    ArmGeometry, base_to_camera, camera_pose, camera_to_base, marker_normal_in_camera, wrap_angle)
from twolink_kinematics.ik import camera_ik_all, near, pick_branch, virtual_elbow


LIMIT_ANGLE_SCALE = math.radians(0.5)   # 각도 한계(영상 중앙, 팔꿈치)를 넘은 각도에 주는 벌점의 척도 [rad]
LIMIT_DISTANCE_SCALE = 0.005            # 최소 거리보다 가까워진 거리에 주는 벌점의 척도 [m]
MAX_REFINE_STEP = 0.3                   # 목표 자세를 한 번에 옮기는 최대 크기 [rad]
ELBOW_MARGIN = math.radians(5.0)        # 팔꿈치 방향이 바뀌는 경계에서 띄워 두는 각도 [rad]
GOAL_STEP_SCALE = 0.2                   # 목표 자세가 직전 목표에서 멀어지는 것에 주는 벌점의 척도 [rad]


def soften(error):
    """잔차의 크기가 1을 넘으면 비용이 제곱 대신 선형으로 늘어나게 바꾼다 (Huber 비용)."""
    size = abs(error)
    return error if size <= 1.0 else math.copysign(math.sqrt(2.0 * size - 1.0), error)


@dataclass
class TrackerConfig:
    """추종 로직의 설정값."""

    desired_distance: float = 0.30   # 마커와 유지할 거리 [m]
    distance_min: float = 0.15       # 카메라가 마커에 이보다 가까이 가지 않는다 [m]
    distance_max: float = 0.60       # 시작 자세를 찾을 때 쓰는 거리의 상한 [m]
    distance_rate: float = 0.4       # 거리 기준을 옮기는 속도 [m/s]
    # 영상 중앙 오차 c, 거리 오차 dD, 정면 각도 오차 psi의 절충 비용
    # J = (c / center_scale)^2 + (dD / distance_scale)^2 + facing_weight * (psi / facing_scale)^2
    facing_weight: float = 4.0       # 클수록 마커 정면을 더 따라간다. 0이면 중앙과 거리만 맞춘다.
    center_scale: float = math.radians(5.0)    # [rad]
    distance_scale: float = 0.05     # [m]
    facing_scale: float = math.radians(10.0)   # [rad]
    center_limit: float = math.radians(20.0)   # 마커가 영상 중앙에서 벗어날 수 있는 한계 [rad]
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


class Tracker:
    """마커 추종 계산기. update_state, update_marker로 입력을 넣고 step으로 명령을 얻는다."""

    def __init__(self, geometry=None, config=None):
        self.geometry = geometry or ArmGeometry()
        self.config = config or TrackerConfig()

        self.q = None             # 연속 관절각 (+-pi에서 끊기지 않게 이어 붙인 값)
        self.q_raw_prev = None    # 로봇이 보고한 직전 관절각
        self.qvel = np.zeros(2)
        self.q_time = None

        self.p_marker = None      # 필터를 거친 마커의 base 좌표
        self.marker_range = None  # 필터를 거친 카메라와 마커 사이 거리 [m]
        self.marker_time = None
        self.normal_angle = None  # 마커 법선의 base 수평면 각도 (필터를 거친 값)
        self.normal_time = None

        self.tracking = False
        self.branch = 1           # 사용 중인 팔꿈치 해 (+1 또는 -1)
        self.distance_ref = None  # 비용에 쓰는 거리 기준. 목표 거리 쪽으로 천천히 옮긴다 [m]
        self.center = None        # 목표 자세의 영상 중앙 오차 [rad]
        self.distance = None      # 목표 자세의 카메라와 마커 사이 거리 [m]
        self.psi = None           # 목표 자세의 정면 각도 오차 [rad]. 법선을 모르면 None
        self.q_goal = None        # 목표 관절각
        self.q_cmd = None         # 로봇에 보내는 관절 명령

    # ---------------- 입력 ----------------
    def update_state(self, q1, q2, qvel1, qvel2, now):
        """로봇이 보고한 관절각과 각속도를 반영한다."""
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

    def update_marker(self, x_cam, z_cam, quaternion, now):
        """마커를 찾은 프레임의 관측값(카메라 좌표계)을 반영한다."""
        if self.q is None or not (math.isfinite(x_cam) and math.isfinite(z_cam)) or z_cam <= 0.0:
            return
        cam_x, cam_y, heading = camera_pose(self.q[0], self.q[1], self.geometry)
        origin = np.array([cam_x, cam_y])
        p_new = np.array(camera_to_base(self.q[0], self.q[1], x_cam, z_cam, self.geometry))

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

    def facing_known(self, now):
        """마커 법선을 최근에 봐서 정면 각도를 비용에 넣을 수 있는지 확인한다."""
        cfg = self.config
        return (cfg.facing_weight > 0.0 and self.normal_angle is not None
                and now - self.normal_time < cfg.facing_timeout)

    def pose_errors(self, q):
        """관절각 q에서의 (영상 중앙 오차 [rad], 카메라와 마커 사이 거리 [m], 정면 각도 오차 [rad])."""
        x_cam, z_cam = base_to_camera(q[0], q[1], self.p_marker[0], self.p_marker[1], self.geometry)
        psi = None
        if self.normal_angle is not None:
            # 광축이 마커 법선의 반대 방향을 향하면 정면이다.
            psi = wrap_angle(q[0] + q[1] + self.geometry.camera_yaw - (self.normal_angle + math.pi))
        return math.atan2(x_cam, z_cam), math.hypot(x_cam, z_cam), psi

    def residuals(self, q, q_previous, use_facing):
        """절충 비용 J의 잔차 벡터 (J = 잔차 제곱합). q_previous는 직전 주기의 목표 자세다."""
        cfg = self.config
        center, distance, psi = self.pose_errors(q)
        elbow = self.branch * virtual_elbow(self.p_marker, q[0], self.geometry.link1_length)
        return np.array([
            center / cfg.center_scale,
            # 팔이 닿지 않는 거리 때문에 영상 중앙을 포기하지 않도록 거리 오차의 영향을 제한한다.
            soften((distance - self.distance_ref) / cfg.distance_scale),
            math.sqrt(cfg.facing_weight) * psi / cfg.facing_scale if use_facing else 0.0,
            # 마커가 화면 가장자리로 나가거나 카메라가 마커에 너무 가까워지지 않게 막는 벌점
            max(abs(center) - cfg.center_limit, 0.0) / LIMIT_ANGLE_SCALE,
            max(cfg.distance_min - distance, 0.0) / LIMIT_DISTANCE_SCALE,
            # 팔꿈치 방향을 유지한다 (반대 방향의 자세로 가며 팔을 크게 휘두르지 않게).
            (max(ELBOW_MARGIN - elbow, 0.0)
             + max(elbow - (math.pi - ELBOW_MARGIN), 0.0)) / LIMIT_ANGLE_SCALE,
            # 측정 잡음 때문에 목표 자세가 흔들리지 않도록 직전 목표 가까이에 머물게 한다.
            (q[0] - q_previous[0]) / GOAL_STEP_SCALE,
            (q[1] - q_previous[1]) / GOAL_STEP_SCALE])

    def refine_goal(self, q_start, use_facing):
        """q_start에서 출발해 절충 비용이 줄어드는 쪽으로 목표 자세를 옮긴다 (Levenberg-Marquardt).

        가까운 최솟값으로만 가므로, 목표가 멀리 떨어진 자세로 갑자기 바뀌지 않는다.
        """
        q_start = np.array(q_start, dtype=float)
        q = q_start.copy()
        r = self.residuals(q, q_start, use_facing)
        cost = float(r @ r)
        damping = 1e-3
        for _ in range(20):
            jacobian = np.empty((len(r), 2))
            for k in range(2):
                dq = np.zeros(2)
                dq[k] = 1e-5
                jacobian[:, k] = (self.residuals(q + dq, q_start, use_facing)
                                  - self.residuals(q - dq, q_start, use_facing)) / 2e-5
            # 직전 목표에 머물게 하는 항이 있어 hessian은 항상 역행렬을 가진다.
            hessian = jacobian.T @ jacobian
            step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), -jacobian.T @ r)
            size = float(np.linalg.norm(step))
            if size > MAX_REFINE_STEP:
                step *= MAX_REFINE_STEP / size
            r_new = self.residuals(q + step, q_start, use_facing)
            cost_new = float(r_new @ r_new)
            if cost_new >= cost:
                damping *= 10.0
                if damping > 1e6:
                    break
                continue
            converged = cost - cost_new < 1e-9
            q, r, cost = q + step, r_new, cost_new
            damping = max(damping * 0.3, 1e-6)
            if converged:
                break
        return q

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
            self.distance_ref = self.marker_range   # 지금 거리에서 시작해 방향부터 맞춘다.
            # 지금 자세의 팔꿈치 방향을 그대로 쓴다 (반대 해로 가며 팔을 크게 휘두르지 않게).
            elbow = virtual_elbow(self.p_marker, self.q_cmd[0], self.geometry.link1_length)
            self.branch = 1 if elbow >= 0.0 else -1
            # 마커를 영상 중앙에 두는 역기구학 해에서 출발한다.
            self.q_goal, _ = self.solve(self.distance_ref)

        # 거리 기준을 목표 거리 쪽으로 천천히 옮기고, 목표 자세를 절충 비용이 줄어드는 쪽으로 옮긴다.
        max_change = cfg.distance_rate * dt
        self.distance_ref += float(
            np.clip(cfg.desired_distance - self.distance_ref, -max_change, max_change))
        use_facing = self.facing_known(now)
        self.q_goal = self.refine_goal(self.q_goal, use_facing)
        self.center, self.distance, psi = self.pose_errors(self.q_goal)
        self.psi = psi if use_facing else None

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
