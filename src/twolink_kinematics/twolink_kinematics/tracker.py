"""마커 관측값과 로봇 상태로 관절 목표를 계산하는 추종 로직.

ROS에 의존하지 않는 순수 계산 모듈이다. 시각은 모두 호출하는 쪽에서 넘겨받는다.

동작 순서
1. 카메라 측정값과 현재 관절각으로 마커의 base 좌표를 구하고 필터를 건다.
2. 추종을 시작할 때는 마커를 정렬 기준선 위에 두는 역기구학 해 중 지금 자세와 팔꿈치 방향이 같은 것을
   목표 자세로 삼는다.
3. 매 주기 목표 자세의 후보를 모두 구하고, 좌우 정렬, 거리, 마커 정면 각도, 이동량의 절충 비용이 가장 작은
   것을 고른다.
   - 후보는 마커를 정렬 기준선과 목표 거리의 허용 오차 안에 두는 자세를 격자로 나눠 팔꿈치 양쪽 방향에서
     구한 것과, 직전 목표 근처에서 비용을 줄여 얻은 자세다.
   - 그 자세로 가는 동안 마커가 화면 밖으로 나가는 후보는 제외한다.
   - 각도는 직전 목표에 가장 가까운 표현으로 골라서, 팔이 한 바퀴 돌아가지 않게 한다.
   관절이 2개라 정렬, 거리, 정면을 모두 정확히 맞출 수는 없다. 마커를 정렬 기준선과 목표 거리의 허용 오차
   안에 두는 것을 먼저 지키고, 그 안에서 정면 각도를 맞춘다. 팔꿈치 방향은 묶어 두지 않으므로, 팔이 완전히
   접힌 상태를 지나 반대쪽 팔꿈치 방향의 자세로 넘어갈 수 있다.
4. 정면 각도 오차가 reposition_enter보다 커지면 위치 잡기 단계로 바꾼다. 이 단계에서는 거리를 신경 쓰지 않고
   (distance_min ~ distance_max 안이면 된다) 좌우 정렬과 정면 각도만 맞춘다. 정렬과 정면 두 조건은 관절 2개로
   맞출 수 있어서, 카메라가 마커 법선의 연장선 위로 옮겨 간다. 정면 각도 오차가 reposition_exit 아래로 줄면
   그때의 거리에서 목표 거리 쪽으로 거리 기준을 되돌린다. 되돌리는 동안 정면 각도 오차가 reposition_exit를
   넘으면 거리 기준을 그 자리에 멈춰서, 위치 잡기 단계와 거리 되돌리기를 오가며 흔들리지 않게 한다.
5. 속도 제한을 두고 목표 관절각 쪽으로 명령을 옮긴다.

좌우 정렬과 거리는 렌즈가 아니라 정렬 기준점(link2 끝점)에서 잰다. 정렬 기준선은 정렬 기준점에서
광축 방향으로 뻗은 직선이다. 마커의 base 좌표는 렌즈의 실제 위치로 구하므로, 렌즈가 기준점에서
치우친 만큼은 마커, 렌즈, 기준점이 이루는 삼각형으로 보정된다.
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np

from twolink_kinematics.arm_model import (
    ArmGeometry, aim_geometry, base_to_camera, camera_pose, camera_to_base, marker_normal_in_camera,
    wrap_angle)
from twolink_kinematics.ik import (
    camera_ik_all, camera_ik_offset, near, pick_branch, virtual_elbow)


LIMIT_ANGLE_SCALE = math.radians(0.5)   # 각도 한계(좌우 정렬)를 넘은 각도에 주는 벌점의 척도 [rad]
LIMIT_DISTANCE_SCALE = 0.005            # 거리 한계(허용 오차, 최소 거리)를 넘은 길이에 주는 벌점의 척도 [m]
MAX_REFINE_STEP = 0.3                   # 목표 자세를 한 번에 옮기는 최대 크기 [rad]
GOAL_STEP_SCALE = 0.2                   # 목표 자세가 직전 목표에서 멀어지는 것에 주는 벌점의 척도 [rad]
CANDIDATE_STEPS = (-1.0, -0.5, 0.0, 0.5, 1.0)   # 후보 자세를 만들 때 허용 오차에 곱하는 비율
PATH_CHECK_MIN = 0.3                    # 지금 명령에서 이보다 멀리 있는 후보만 가는 길을 확인한다 [rad]
PATH_SAMPLES = 6                        # 가는 길에서 확인하는 자세의 수
PATH_VIEW_LIMIT = math.radians(30.0)    # 가는 길에서 마커가 영상 중심에서 벗어나도 되는 각도 [rad]
REPOSITION_DISTANCE_STEP = 0.03         # 위치 잡기 단계에서 후보 자세를 만들 때 거리의 간격 [m]


@dataclass
class TrackerConfig:
    """추종 로직의 설정값."""

    desired_distance: float = 0.30   # 마커와 유지할 거리 [m]
    # 정면을 맞추려고 벗어나도 되는 허용 오차 [m]
    centerline_tolerance: float = 0.02   # 정렬 기준선에서 마커까지의 거리
    distance_tolerance: float = 0.02     # 정렬 기준점과 마커 사이의 거리와 목표 거리의 차이
    distance_min: float = 0.15       # 정렬 기준점이 마커에 이보다 가까이 가지 않는다 [m]
    distance_max: float = 0.60       # 시작 자세를 찾을 때 쓰는 거리의 상한 [m]
    distance_rate: float = 0.4       # 거리 기준을 옮기는 속도 [m/s]
    # 좌우 정렬 오차 c, 거리 오차 dD, 정면 각도 오차 psi의 절충 비용
    # J = (c / center_scale)^2 + (dD / distance_scale)^2 + facing_weight * (psi / facing_scale)^2
    # 허용 오차(centerline_tolerance, distance_tolerance)를 넘으면 큰 벌점을 더해서 위치를 먼저 맞춘다.
    facing_weight: float = 4.0       # 클수록 마커 정면을 더 따라간다. 0이면 중앙과 거리만 맞춘다.
    center_scale: float = math.radians(5.0)    # [rad]
    distance_scale: float = 0.05     # [m]
    facing_scale: float = math.radians(10.0)   # [rad]
    center_limit: float = math.radians(20.0)   # 마커가 정렬 기준선에서 벗어날 수 있는 각도의 한계 [rad]
    facing_timeout: float = 0.5      # 마커 법선을 이 시간 안에 봤을 때만 정면 각도를 고려 [s]
    # 위치 잡기 단계: 정면 각도 오차가 reposition_enter를 넘으면 거리를 무시하고 정면부터 맞춘다.
    # reposition_exit 아래로 줄면 끝낸다. 두 값의 차이가 단계가 자꾸 바뀌는 것을 막는다.
    reposition_enter: float = math.radians(20.0)   # [rad]
    reposition_exit: float = math.radians(8.0)     # [rad]
    # 마커 추정 필터 (1이면 필터 없음). 좌우 방향은 빠르게, 거리는 천천히 반영한다.
    filter_direction: float = 0.7
    filter_distance: float = 0.25
    filter_facing: float = 0.3
    gain: float = 10.0               # 목표 관절각 추종 게인 [1/s]
    max_joint_vel: float = 3.0       # 관절 최대 속도 [rad/s]
    deadband: float = 0.008          # 이보다 작은 관절각 오차는 무시 [rad]
    max_lead: float = 0.8            # 명령이 실제 관절각보다 앞설 수 있는 최대값 [rad]
    # 로봇이 명령을 따라오는 지연 시간 [s]. 명령을 (명령 속도 x 이 시간)만큼 앞에 두어 지연을 보상한다.
    # 0이면 보상하지 않는다. 실제 로봇에서는 1 / response_gain (약 0.19 s)까지가 의미 있는 값이다.
    lag_time: float = 0.0
    # 영상에 찍힌 순간의 관절각이 robot_state로 도착하는 시각과 영상이 도착하는 시각의 차이 [s].
    # 양수이면 상태가 영상보다 늦게 온다는 뜻이고, 그 순간의 관절각을 로봇 응답 모델로 예측해서 쓴다.
    # 음수이면 상태가 먼저 온다는 뜻이고, 영상이 마지막 상태보다 앞선 순간이면 직전 상태와 보간해서 쓴다.
    # 0이면 보정하지 않고 마지막으로 받은 관절각을 그대로 쓴다.
    # 실제 로봇 측정값: serial_node가 상태를 다음 주기에 발행하면 +0.08, 받은 즉시 발행하면 -0.03.
    state_delay: float = 0.0
    # 로봇 응답 모델 (실제 로봇 측정값): 보낸 명령은 response_dead_time 뒤부터 robot_state에 나타나고,
    # 그 뒤에는 관절각이 (명령 - 관절각) x response_gain의 속도로 명령에 다가간다.
    response_gain: float = 5.3       # [1/s]
    # serial_node가 상태를 다음 주기에 발행하면 0.20, 받은 즉시 발행하면 0.10
    response_dead_time: float = 0.20   # [s]
    marker_timeout: float = 0.5      # 마커를 이 시간 동안 못 보면 정지 [s]
    state_timeout: float = 0.5       # 로봇 상태가 이 시간 동안 없으면 명령 중단 [s]


class Tracker:
    """마커 추종 계산기. update_state, update_marker로 입력을 넣고 step으로 명령을 얻는다."""

    def __init__(self, geometry=None, config=None):
        self.geometry = geometry or ArmGeometry()
        self.aim = aim_geometry(self.geometry)   # 정렬 기준점을 기준으로 목표 자세를 계산할 때 쓰는 치수
        self.config = config or TrackerConfig()

        self.q = None             # 연속 관절각 (+-pi에서 끊기지 않게 이어 붙인 값)
        self.q_raw_prev = None    # 로봇이 보고한 직전 관절각
        self.q_before = None      # 직전에 받은 연속 관절각과 받은 시각 (영상 시각의 관절각을 보간할 때 쓴다)
        self.q_before_time = None
        self.qvel = np.zeros(2)
        self.q_time = None

        self.p_marker = None      # 필터를 거친 마커의 base 좌표
        self.marker_time = None
        self.normal_angle = None  # 마커 법선의 base 수평면 각도 (필터를 거친 값)
        self.normal_time = None

        self.tracking = False
        self.repositioning = False   # 위치 잡기 단계 (거리를 무시하고 정렬과 정면만 맞춘다)
        self.returning = False       # 위치 잡기를 마치고 거리 기준을 목표 거리로 되돌리는 중
        self.branch = 1           # 추종을 시작할 때의 팔꿈치 해 (+1 또는 -1)
        self.distance_ref = None  # 거리 기준. 목표 거리 쪽으로 천천히 옮긴다 [m]
        self.distance_target = None   # 비용에 쓰는 목표 거리. 닿을 수 있는 거리 중 거리 기준에 가장 가까운 값 [m]
        self.center = None        # 목표 자세에서 정렬 기준선과 마커 방향 사이의 각도 [rad]
        self.distance = None      # 목표 자세의 정렬 기준점과 마커 사이 거리 [m]
        self.psi = None           # 목표 자세의 정면 각도 오차 [rad]. 법선을 모르면 None
        self.q_goal = None        # 목표 관절각
        self.q_cmd = None         # 로봇에 보내는 관절 명령
        self.sent = deque(maxlen=40)   # 최근에 보낸 명령 (시각, 관절 명령). 관절각을 예측할 때 쓴다.

    # ---------------- 입력 ----------------
    def update_state(self, q1, q2, qvel1, qvel2, now):
        """로봇이 보고한 관절각과 각속도를 반영한다."""
        q_raw = np.array([q1, q2], dtype=float)
        if not np.all(np.isfinite(q_raw)):
            return
        if self.q is None:
            self.q = q_raw.copy()
        else:
            self.q_before, self.q_before_time = self.q, self.q_time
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
        # 받은 관절각은 영상보다 오래된 값이라, 그대로 쓰면 팔이 도는 동안 마커가 움직인 것처럼 계산된다.
        delay = self.config.state_delay
        q = self.state_at(now + delay) if delay != 0.0 else self.q
        cam_x, cam_y, heading = camera_pose(q[0], q[1], self.geometry)
        origin = np.array([cam_x, cam_y])
        p_new = np.array(camera_to_base(q[0], q[1], x_cam, z_cam, self.geometry))

        if self.p_marker is None or not self.tracking or not self.marker_fresh(now):
            # 다시 보이기 시작하면 이전 위치를 버리고 필터를 새로 시작한다.
            self.p_marker = p_new
        else:
            # 변화량을 시선 방향(거리)과 그에 수직인 방향(좌우)으로 나눠 다른 비율로 반영한다.
            line_of_sight = p_new - origin
            line_of_sight /= max(float(np.linalg.norm(line_of_sight)), 1e-6)
            delta = p_new - self.p_marker
            along = float(delta @ line_of_sight) * line_of_sight
            across = delta - along
            self.p_marker = (self.p_marker + self.config.filter_direction * across
                             + self.config.filter_distance * along)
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

    def predict_q(self, target):
        """마지막으로 받은 관절각에서 출발해, 그동안 보낸 명령과 응답 모델로 target 시각에 받을 관절각을 예측한다."""
        cfg = self.config
        q = self.q.copy()
        t = self.q_time
        while t < target - 1e-9:
            step = min(0.01, target - t)
            command = None
            for stamp, sent in self.sent:
                if stamp > t - cfg.response_dead_time:
                    break
                command = sent
            if command is not None:
                q += (command - q) * (1.0 - math.exp(-cfg.response_gain * step))
            t += step
        return q

    def state_at(self, target):
        """target 시각에 해당하는 관절각. 마지막 상태보다 뒤이면 예측하고, 앞이면 직전 상태와 보간한다."""
        if target >= self.q_time or self.q_before is None or self.q_time <= self.q_before_time:
            return self.predict_q(target)
        ratio = max((target - self.q_before_time) / (self.q_time - self.q_before_time), 0.0)
        return self.q_before + (self.q - self.q_before) * ratio

    def send(self, now, command):
        """보내는 명령을 기록하고 그대로 돌려준다."""
        self.sent.append((now, np.array(command, dtype=float)))
        return command

    def facing_known(self, now):
        """마커 법선을 최근에 봐서 정면 각도를 비용에 넣을 수 있는지 확인한다."""
        cfg = self.config
        return (cfg.facing_weight > 0.0 and self.normal_angle is not None
                and now - self.normal_time < cfg.facing_timeout)

    def pose_errors(self, q):
        """관절각 q에서의 (좌우 정렬 오차 [rad], 거리 [m], 정면 각도 오차 [rad]).

        좌우 정렬 오차와 거리는 정렬 기준점에서 잰 값이다.
        """
        x_cam, z_cam = base_to_camera(q[0], q[1], self.p_marker[0], self.p_marker[1], self.aim)
        psi = None
        if self.normal_angle is not None:
            # 광축이 마커 법선의 반대 방향을 향하면 정면이다.
            psi = wrap_angle(q[0] + q[1] + self.geometry.camera_yaw - (self.normal_angle + math.pi))
        return math.atan2(x_cam, z_cam), math.hypot(x_cam, z_cam), psi

    def residuals(self, q, q_previous, use_facing):
        """절충 비용 J의 잔차 벡터 (J = 잔차 제곱합). q_previous는 직전 주기의 목표 자세다.

        위치 잡기 단계에서는 목표 거리 항을 빼고, 거리가 distance_max를 넘지 않게만 막는다.
        """
        cfg = self.config
        center, distance, psi = self.pose_errors(q)
        # 위치 잡기 단계에서는 목표 거리와의 차이를 보지 않는다.
        distance_error = 0.0 if self.repositioning else distance - self.distance_target
        return np.array([
            center / cfg.center_scale,
            distance_error / cfg.distance_scale,
            math.sqrt(cfg.facing_weight) * psi / cfg.facing_scale if use_facing else 0.0,
            # 정면을 맞추려고 마커가 정렬 기준선이나 목표 거리의 허용 오차 밖으로 나가지 않게 막는 벌점
            max(abs(distance * math.sin(center)) - cfg.centerline_tolerance, 0.0)
            / LIMIT_DISTANCE_SCALE,
            max(abs(distance_error) - cfg.distance_tolerance, 0.0) / LIMIT_DISTANCE_SCALE,
            # 마커가 화면 가장자리로 나가거나 카메라가 마커에 너무 가까워지지 않게 막는 벌점
            max(abs(center) - cfg.center_limit, 0.0) / LIMIT_ANGLE_SCALE,
            max(cfg.distance_min - distance, 0.0) / LIMIT_DISTANCE_SCALE,
            max(distance - cfg.distance_max, 0.0) / LIMIT_DISTANCE_SCALE,
            # 이동량. 측정 잡음 때문에 목표 자세가 흔들리지 않도록 직전 목표 가까이에 머물게 한다.
            (q[0] - q_previous[0]) / GOAL_STEP_SCALE,
            (q[1] - q_previous[1]) / GOAL_STEP_SCALE])

    def cost(self, q, q_previous, use_facing):
        """관절각 q의 절충 비용 J."""
        r = self.residuals(q, q_previous, use_facing)
        return float(r @ r)

    def refine_goal(self, q_init, q_previous, use_facing):
        """q_init에서 출발해 절충 비용이 줄어드는 쪽으로 자세를 옮긴다 (Levenberg-Marquardt).

        가까운 최솟값으로만 간다. 반환: (자세, 비용)
        """
        q = np.array(q_init, dtype=float)
        r = self.residuals(q, q_previous, use_facing)
        cost = float(r @ r)
        damping = 1e-3
        for _ in range(20):
            jacobian = np.empty((len(r), 2))
            for k in range(2):
                dq = np.zeros(2)
                dq[k] = 1e-5
                jacobian[:, k] = (self.residuals(q + dq, q_previous, use_facing)
                                  - self.residuals(q - dq, q_previous, use_facing)) / 2e-5
            # 직전 목표에 머물게 하는 항이 있어 hessian은 항상 역행렬을 가진다.
            hessian = jacobian.T @ jacobian
            step = np.linalg.solve(hessian + damping * np.diag(np.diag(hessian)), -jacobian.T @ r)
            size = float(np.linalg.norm(step))
            if size > MAX_REFINE_STEP:
                step *= MAX_REFINE_STEP / size
            r_new = self.residuals(q + step, q_previous, use_facing)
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
        return q, cost

    def candidates(self, q_previous):
        """마커를 정렬 기준선과 목표 거리의 허용 오차 안에 두는 자세를 팔꿈치 양쪽 방향에서 모두 구한다.

        각도는 직전 목표 q_previous에 가장 가까운 표현으로 고른다 (팔이 한 바퀴 돌아가지 않게).
        """
        cfg = self.config
        if self.repositioning:
            # 위치 잡기 단계에서는 거리를 정하지 않으므로 거리 범위 전체를 후보로 삼는다.
            count = int(round((cfg.distance_max - cfg.distance_min) / REPOSITION_DISTANCE_STEP))
            distances = [cfg.distance_min + REPOSITION_DISTANCE_STEP * i for i in range(count + 1)]
        else:
            distances = [self.distance_target + step * cfg.distance_tolerance
                         for step in CANDIDATE_STEPS]
        found = []
        for distance in distances:
            for lateral_step in CANDIDATE_STEPS:
                lateral = lateral_step * cfg.centerline_tolerance
                depth = math.sqrt(max(distance * distance - lateral * lateral, 0.0))
                for q in camera_ik_offset(self.p_marker, lateral, depth, self.aim):
                    found.append(near(q, q_previous))
        return found

    def marker_stays_in_view(self, q):
        """지금 명령 자세에서 q까지 관절 공간의 직선으로 가는 동안 마커가 계속 화면 안에 있는지 확인한다."""
        if float(np.max(np.abs(q - self.q_cmd))) < PATH_CHECK_MIN:
            return True
        for k in range(1, PATH_SAMPLES + 1):
            q_k = self.q_cmd + (q - self.q_cmd) * k / PATH_SAMPLES
            x_cam, z_cam = base_to_camera(
                q_k[0], q_k[1], self.p_marker[0], self.p_marker[1], self.geometry)
            if z_cam <= 0.0 or abs(math.atan2(x_cam, z_cam)) > PATH_VIEW_LIMIT:
                return False
        return True

    def choose_goal(self, q_previous, use_facing):
        """목표 자세의 후보 가운데 절충 비용이 가장 작은 것을 고른다. q_previous는 직전 주기의 목표 자세다."""
        q_previous = np.array(q_previous, dtype=float)
        # 직전 목표 근처에서 비용을 줄여 얻은 자세. 마커가 조금씩 움직일 때는 대개 이 자세가 뽑힌다.
        best, best_cost = self.refine_goal(q_previous, q_previous, use_facing)
        # 허용 오차 안의 자세 전체에서 가장 나은 것. 팔꿈치 반대쪽처럼 멀리 떨어진 자세가 더 나은 경우를 찾는다.
        options = [q for q in self.candidates(q_previous) if self.marker_stays_in_view(q)]
        if options:
            costs = [self.cost(q, q_previous, use_facing) for q in options]
            q, cost = self.refine_goal(options[int(np.argmin(costs))], q_previous, use_facing)
            if cost < best_cost - 1e-6:
                best = q
        return best

    def solve(self, distance):
        """마커를 중앙, 거리 distance에 두는 관절각. 닿지 않으면 닿는 거리 중 가장 가까운 것을 쓴다.

        반환: (목표 관절각, 실제 거리)
        """
        cfg = self.config
        steps = int(round((cfg.distance_max - cfg.distance_min) / 0.01))
        grid = [cfg.distance_min + 0.01 * i for i in range(steps + 1)]
        for candidate in [distance] + sorted(grid, key=lambda d: abs(d - distance)):
            solutions, actual, reachable = camera_ik_all(self.p_marker, candidate, self.aim)
            if reachable:
                return near(pick_branch(solutions, self.branch), self.q_cmd), actual
        solutions, actual, _ = camera_ik_all(self.p_marker, distance, self.aim)
        return near(pick_branch(solutions, self.branch), self.q_cmd), actual

    def facing_now(self, now, use_facing):
        """지금 자세의 정면 각도 오차 [rad]. 정면 각도를 고려할 수 없으면 None."""
        if not use_facing:
            return None
        return self.pose_errors(self.estimate_q(now))[2]

    def facing_off(self, now, use_facing):
        """지금 자세의 정면 각도 오차가 reposition_exit보다 큰지 확인한다."""
        psi = self.facing_now(now, use_facing)
        return psi is not None and abs(psi) > self.config.reposition_exit

    def update_phase(self, now, use_facing):
        """정면 각도 오차로 위치 잡기 단계를 시작하거나 끝낸다."""
        cfg = self.config
        psi = self.facing_now(now, use_facing)
        if psi is None:
            # 법선을 모르면 정면을 맞출 수 없으므로 위치 잡기를 그만두고 거리를 되돌린다.
            if self.repositioning:
                self.repositioning = False
                self.returning = False
            return
        if not self.repositioning and abs(psi) > cfg.reposition_enter:
            self.repositioning = True
            self.returning = False
        elif self.repositioning and abs(psi) < cfg.reposition_exit:
            # 정면을 맞춘 지금 거리에서 출발해 목표 거리로 천천히 되돌린다.
            self.repositioning = False
            self.returning = True
            self.distance_ref = self.pose_errors(self.estimate_q(now))[1]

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
            return self.send(now, self.q_cmd)

        if not self.tracking:
            self.tracking = True
            self.repositioning = False
            self.returning = False
            self.q_cmd = self.estimate_q(now)
            # 지금 거리에서 시작해 방향부터 맞춘다.
            self.distance_ref = self.pose_errors(self.q_cmd)[1]
            # 처음에는 지금 자세와 팔꿈치 방향이 같은 해에서 출발한다 (팔을 크게 휘두르지 않게).
            elbow = virtual_elbow(self.p_marker, self.q_cmd[0], self.geometry.link1_length)
            self.branch = 1 if elbow >= 0.0 else -1
            self.q_goal = None

        use_facing = self.facing_known(now)
        self.update_phase(now, use_facing)

        # 거리 기준을 목표 거리 쪽으로 천천히 옮긴다. 위치 잡기 단계와, 위치 잡기를 마치고 되돌리는 동안
        # 정면이 다시 틀어진 때에는 옮기지 않는다.
        if not self.repositioning and not (self.returning and self.facing_off(now, use_facing)):
            max_change = cfg.distance_rate * dt
            self.distance_ref += float(
                np.clip(cfg.desired_distance - self.distance_ref, -max_change, max_change))
            if abs(self.distance_ref - cfg.desired_distance) < 1e-9:
                self.returning = False
        if self.q_goal is None:
            self.q_goal = self.solve(self.distance_ref)[0]
        # 마커를 정렬 기준선 위에 둘 때 닿을 수 있는 거리 중 거리 기준에 가장 가까운 값을 목표 거리로 삼는다.
        # 팔이 닿지 않는 거리를 맞추려고 좌우 정렬을 포기하지 않게 하기 위해서다.
        self.distance_target = camera_ik_all(self.p_marker, self.distance_ref, self.aim)[1]
        self.q_goal = self.choose_goal(self.q_goal, use_facing)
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
        if cfg.lag_time <= 0.0:
            return self.send(now, self.q_cmd)
        # 지연 보상: 보내는 명령만 앞에 두고 q_cmd는 그대로 둔다. 보상을 더해도 max_lead를 넘지 않게 한다.
        ahead = self.q_cmd + cfg.lag_time * q_dot
        return self.send(now, q_est + np.clip(ahead - q_est, -cfg.max_lead, cfg.max_lead))
