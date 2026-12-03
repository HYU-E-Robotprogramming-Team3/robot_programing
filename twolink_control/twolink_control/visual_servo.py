#!/usr/bin/env python3
"""ArUco 마커 추종 노드 (역기구학 기반 Position-Based Visual Servoing).

카메라는 twolink 로봇 끝(link2)에 달려 수평 방향을 바라본다.
두 관절(q1, q2)은 모두 수직축(+Z) 회전 -> 수평면 2자유도.

[1] 순기구학 + 카메라 측정 -> 마커의 base 좌표
      o_c(q) = L1*[c1, s1] + R(q1+q2) [cx, cy]         (카메라 광학중심)
      d(q)   = [cos(q1+q2+yaw), sin(q1+q2+yaw)]          (광축 방향)
      x(q)   = [sin(..), -cos(..)]                         (영상 오른쪽 방향)
      p      = o_c + X*x + Z*d                             (X: 영상 중앙 세로선과 마커의 좌우 거리, Z: 마커 거리)

[2] 목표: 마커가 광축 위(영상 좌우 중앙), 거리 D 에 오도록
      p = L1*[c1, s1] + R(q1+q2) [cx + D, cy]
    -> v = [cx, cy] + D*[cos(yaw), sin(yaw)] (joint2 -> 마커, link2 좌표계) 를
       길이 r2 = |v|, 각도 오프셋 b = atan2(vy, vx) 인 가상 link2 로 보면
       일반 2링크 역기구학과 같다.
      cos(g) = (|p|^2 - L1^2 - r2^2) / (2 L1 r2)          (g: 가상 팔꿈치 각)
      q1     = atan2(py, px) - atan2(r2 sin g, L1 + r2 cos g)
      q2     = g - b
    두 해(g = +-acos) 중 하나만 사용 (elbow 파라미터).
    g 가 0 또는 pi 근처(팔이 완전히 펴짐/접힘)는 특이점이라 마커가 조금만 흔들려도
    해가 크게 튄다 -> |g| 를 [m, pi - m] 안으로 제한 (singularity_margin).
    D 로는 팔이 닿지 않거나 관절 범위를 넘으면, 범위 안에서 마커를 중앙에 두는
    해 중 거리가 D 에 가장 가까운 해를 고른다 (방향 우선, 거리 2순위).

    연속 관절각: 보드는 관절각을 (-pi, pi] 로 잘라서 보고하지만 목표각은 wrap 하지
    않는다. 같은 각도를 3.27 / -3.01 처럼 다른 표현으로 번갈아 보내면 보드가 오차를
    약 2pi 로 보고 반대로 휘두른다(발작). -> 측정값을 이어 붙여 연속 각도로 추적하고
    목표각도 항상 그 연속 각도로 보낸다 (표현이 뒤집히지 않음). 관절 제한은 기본 없음.

[2.5] 거리 선택 (방향 1순위, 거리/정면 2순위)
    중앙 정렬(마커를 광축 위에)은 항상 지키는 조건이다. 그래도 자유도가 1개 남는데
    (거리 D), D 에 따라 카메라가 마커를 보는 각도 psi 가 달라진다.
      n      = R(q_marker)[:, 2]                 (마커 법선, 카메라 좌표계)
      n_w    = n_x * x + n_z * d                  (마커 법선, base 수평면)
      psi(D) = (IK(D) 의 광축 각) - atan2(-n_w)   (0 = 마커와 평행하게 정면)
      J(D)   = ((D - D*) / s_d)^2 + w_psi * (psi(D) / s_psi)^2
    J 가 최소인 D 를 고르고, 거리 목표를 그 D 로 천천히 옮긴다.
    (2자유도라 위치와 정면 각도를 동시에 정확히 맞출 수는 없어 가중 비용으로 절충)

[2.6] 거리 선택 band 모드 (facing_mode:=band, 기본은 weighted = 위 [2.5])
    거리 우선: D* +- band_tol 안의 거리만 후보로, 그 안에서 psi 가 작은 거리를 고른다.
      비용 max(0, |psi| - band_deadband)^2  -> 데드밴드(2도) 안이면 모두 동점
      동점이면 D* 에 가장 가까운 것 (거리 우선). 단 이전 선택도 조건을 만족하면 D* 에
      band_hyst(1 cm) 이상 가까워질 때만 옮기고, 이전 선택의 |psi| 가 데드밴드 + 1.5도를
      넘을 때만 떠남 (데드밴드 경계가 노이즈로 흔들려도 거리는 그대로)
      후보 1 mm 간격, 팔이 펴진 특이자세(|g| < band_sing_margin)는 제외 (없을 때만 허용)
      범위 안에서는 거리 목표를 band_rate(0.05 m/s)로 천천히, 범위 밖이면 distance_rate 로 빠르게
      법선이 없거나 오래되면 이전 거리 유지 (D* 로 점프 안 함)
    범위 안에 닿는 거리가 없으면 닿는 거리 중 D* 에 가장 가까운 것 (거리 우선).

[2.7] 팔꿈치 방향(마커를 보는 쪽) 전환 (elbow_switch)
    두 역기구학 해(팔꿈치 +/-)는 마커를 서로 반대쪽에서 본다. 해 하나만 쓰면 처음 쪽에서만
    따라가서, 마커를 돌리면 반대쪽이 훨씬 평행한데도 비스듬하게 따라간다.
    -> 반대쪽 해의 psi 가 switch_deg 이상 작은 상태가 switch_hold 초 이어지면 전환.
    전환은 관절각을 바로 반대 해로 보내지 않고(중간 자세에서 마커가 화면 밖으로 나감),
    마커를 영상 중앙에 둔 채 q1 을 transit_rate 로 돌린다:
      q1 을 정하면 joint2 위치가 정해지고, 광축이 마커를 지나는 q2 와 거리 D 가 유일하게 정해짐
      (centered_from_q1). 팔이 마커 쪽으로 쭉 펴지는 자세(가상 팔꿈치 g = 0)를 지나 반대쪽으로.
    넘어가는 길은 두 가지: 팔을 펴는 쪽(g = 0, 거리 감소) / 접는 쪽(g = pi, 거리 증가, 카메라가
    기둥 너머에서 봄). plan_transit 이 관절 총 이동량이 작은 쪽을 고른다. 펴는 쪽은 거리가
    transit_min_dist 이상, 접는 쪽은 transit_max_dist 이하일 때만. 둘 다 안 되면 전환하지 않는다.
    q2_fold_limit (추종 중 접힘 제한) 은 접는 쪽 전환 동안만 적용하지 않는다.

[3] 목표각으로 속도 제한을 두고 부드럽게 이동 -> des_value 발행

입력  /aruco/pose (geometry_msgs/Pose), robot_state (twolink_msgs/XYpos)
출력  des_value (twolink_msgs/CMD), /visual_servo/markers (RViz 표시)
"""
import math
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Pose, Point
from std_msgs.msg import Bool
from visualization_msgs.msg import Marker, MarkerArray
from twolink_msgs.msg import CMD, XYpos


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def camera_fk(q1, q2, L1, cx, cy, yaw):
    """카메라 광학중심 o, 광축 방향 d, 영상 오른쪽 방향 x (모두 base 수평면)."""
    t12 = q1 + q2
    o = np.array([L1 * math.cos(q1) + cx * math.cos(t12) - cy * math.sin(t12),
                  L1 * math.sin(q1) + cx * math.sin(t12) + cy * math.cos(t12)])
    th = t12 + yaw
    d = np.array([math.cos(th), math.sin(th)])
    x = np.array([math.sin(th), -math.cos(th)])
    return o, d, x


def camera_ik(p, D, L1, cx, cy, yaw, q_ref):
    """마커 위치 p 를 카메라 정면 거리 D 에 두는 관절각 (q_ref 에 가까운 해).

    반환: (q, D_actual, reachable)
    """
    sols, D, reachable = camera_ik_all(p, D, L1, cx, cy, yaw, q_ref)
    best = near(min(sols, key=lambda q: float(np.sum((near(q, q_ref) - q_ref) ** 2))), q_ref)
    return best, D, reachable


def camera_ik_all(p, D, L1, cx, cy, yaw, q_ref=None, margin=0.3):
    """두 해(팔꿈치 +/-)를 모두 반환: ([q_a, q_b], D_actual, reachable)

    가상 팔꿈치각 |g| 를 [margin, pi - margin] 으로 제한해 특이점을 피한다.
    D 로 그 범위를 만족할 수 없으면 경계의 g 로 D 를 다시 계산한다 (reachable=False).
    관절각은 (-pi, pi] 로 정규화해서 반환한다.
    """
    rho = float(np.hypot(p[0], p[1]))
    c = np.array([cx, cy])                       # link2 좌표계 카메라 위치
    u = np.array([math.cos(yaw), math.sin(yaw)])  # link2 좌표계 광축 방향
    v = c + D * u                                 # 가상 link2 벡터 (joint2 -> 마커)
    r2 = float(np.hypot(v[0], v[1]))
    cg = (rho * rho - L1 * L1 - r2 * r2) / (2.0 * L1 * r2)
    cg_lo, cg_hi = math.cos(math.pi - margin), math.cos(margin)
    reachable = cg_lo <= cg <= cg_hi
    if reachable:
        g0 = math.acos(cg)
    else:
        # 특이점/도달 불가 -> 경계 팔꿈치각에서 마커까지 닿는 r2 (=> D) 로 대체
        g0 = math.acos(min(max(cg, cg_lo), cg_hi))
        r2 = -L1 * math.cos(g0) + math.sqrt(max(rho * rho - (L1 * math.sin(g0)) ** 2, 0.0))
        r2 = max(r2, float(np.hypot(*c)) + 1e-3)
        cu = float(c @ u)
        D = -cu + math.sqrt(max(cu * cu - float(c @ c) + r2 * r2, 0.0))
        v = c + D * u
        r2 = float(np.hypot(v[0], v[1]))
        g0 = math.acos(min(max((rho * rho - L1 * L1 - r2 * r2) / (2.0 * L1 * r2), -1.0), 1.0))
    b = math.atan2(v[1], v[0])
    sols = []
    for g in (g0, -g0):
        q1 = math.atan2(p[1], p[0]) - math.atan2(r2 * math.sin(g), L1 + r2 * math.cos(g))
        q2 = g - b
        sols.append(np.array([wrap(q1), wrap(q2)]))
    return sols, D, reachable


def marker_normal(qx, qy, qz, qw):
    """마커 자세 쿼터니언 -> 마커 법선 n = R[:, 2] (카메라 좌표계). 정면이면 (0, 0, -1)."""
    nrm = math.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    if nrm < 1e-9:
        return None
    x, y, z, w = qx / nrm, qy / nrm, qz / nrm, qw / nrm
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def near(q, q_ref):
    """같은 자세의 각도 표현 중 q_ref(연속 각도)에 가장 가까운 것 (2pi 점프 방지)."""
    if q_ref is None:
        return q
    return np.array([q_ref[0] + wrap(q[0] - q_ref[0]), q_ref[1] + wrap(q[1] - q_ref[1])])


def pick_branch(sols, branch, q_ref):
    """역기구학 두 해 중 하나만 선택.

    branch = +1 : 팔꿈치 + 해 (g >= 0, 초기 자세 q2 = +90도와 같은 쪽)
    branch = -1 : 팔꿈치 - 해
    branch =  0 : 현재 자세에 가까운 해
    """
    if branch > 0:
        return [sols[0]]
    if branch < 0:
        return [sols[1]]
    return [min(sols, key=lambda q: float(np.sum((near(q, q_ref) - q_ref) ** 2)))]


def camera_ik_limited(p, D, L1, cx, cy, yaw, q_ref, q1_lim, q2_lim, branch=0, margin=0.3,
                      d_min=0.12, d_max=0.80, d_step=0.01):
    """관절 한계를 고려한 역기구학 (두 해 중 branch 로 하나만 사용).

    목표 거리 D 의 해가 관절 한계 밖이면, 마커를 영상 중앙에 두는 해 중에서
    한계 안에 있고 거리가 D 에 가장 가까운 해를 고른다 (방향 우선, 거리 2순위).
    반환: (q, D_actual, ok)  ok=False 면 한계 안의 해가 없어 가장 가까운 해를 잘라서 반환
    """
    def inside(q):
        return q1_lim[0] <= q[0] <= q1_lim[1] and q2_lim[0] <= q[1] <= q2_lim[1]

    n = int(round((d_max - d_min) / d_step))
    cands = sorted({D} | {d_min + i * d_step for i in range(n + 1)}, key=lambda d: abs(d - D))
    for d in cands:
        sols, d_act, reachable = camera_ik_all(p, d, L1, cx, cy, yaw, q_ref, margin)
        if not reachable:
            continue
        ok = [near(q, q_ref) for q in pick_branch(sols, branch, q_ref)]
        ok = [q for q in ok if inside(q)]
        if ok:
            return min(ok, key=lambda q: float(np.sum((q - q_ref) ** 2))), d_act, True
    sols, d_act, _ = camera_ik_all(p, D, L1, cx, cy, yaw, q_ref, margin)
    q = near(pick_branch(sols, branch, q_ref)[0], q_ref)
    return np.array([np.clip(q[0], *q1_lim), np.clip(q[1], *q2_lim)]), d_act, False


def virtual_elbow(p, q1, L1):
    """가상 팔꿈치각 g: link1 방향과 joint2 -> 마커 방향 사이 각 (camera_ik_all 의 g).

    g >= 0 이면 팔꿈치 + 해(pick_branch +1), g < 0 이면 - 해. g = 0 은 팔이 마커 쪽으로 펴진 자세.
    """
    v = p - L1 * np.array([math.cos(q1), math.sin(q1)])
    return wrap(math.atan2(v[1], v[0]) - q1)


def centered_from_q1(p, q1, L1, cx, cy, yaw):
    """q1 을 정했을 때 마커를 광축 위(영상 좌우 중앙)에 두는 (q, D).

    p = J2 + R(q1+q2) (c + D u),  c = [cx, cy], u = [cos(yaw), sin(yaw)]
    -> |c + D u| = |p - J2| 에서 D, 방향 차이에서 q2.
    """
    v = p - L1 * np.array([math.cos(q1), math.sin(q1)])
    c = np.array([cx, cy])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    cu = float(c @ u)
    D = -cu + math.sqrt(max(cu * cu - float(c @ c) + float(v @ v), 0.0))
    w = c + D * u                                   # link2 좌표계 joint2 -> 마커
    q2 = math.atan2(v[1], v[0]) - math.atan2(w[1], w[0]) - q1
    return np.array([wrap(q1), wrap(q2)]), D


def transit_feasible(p, L1, cx, cy, yaw, min_dist):
    """팔이 펴진 자세(전환 중 카메라가 마커에 가장 가까운 순간)에서도 거리가 min_dist 이상인지."""
    alpha = math.atan2(p[1], p[0])
    _, D = centered_from_q1(p, alpha, L1, cx, cy, yaw)
    return float(np.hypot(p[0], p[1])) > L1 and D >= min_dist


def transit_step(p, q1, q1_goal, new_branch, max_step, L1, fold=False):
    """마커를 중앙에 둔 채 q1 을 max_step 만큼 돌려 팔꿈치를 new_branch 쪽으로 넘긴다.

    아직 넘어가지 않았으면 경계(via)로, 넘어갔으면 q1_goal 로.
      fold=False: via = 마커 방향 alpha (팔이 쭉 펴지는 자세, g = 0)
      fold=True : via = alpha + pi    (팔이 완전히 접히는 자세, g = pi, 카메라가 기둥 너머에서 봄)
    지금 자세는 두 경계 사이 반원 위에 있으므로 via 까지의 최단 경로는 다른 경계를 지나지 않는다.
    반환: (새 q1 (wrap), 완료 여부)
    """
    crossed = (1 if virtual_elbow(p, q1, L1) >= 0.0 else -1) == new_branch
    if not crossed:
        alpha = math.atan2(p[1], p[0]) + (math.pi if fold else 0.0)
        to_alpha = wrap(alpha - q1)
        dirn = 1.0 if to_alpha >= 0.0 else -1.0
        remaining = abs(to_alpha) + max(wrap(q1_goal - alpha) * dirn, 1e-4)
    else:
        rem = wrap(q1_goal - q1)
        dirn = 1.0 if rem >= 0.0 else -1.0
        remaining = abs(rem)
    q1_new = wrap(q1 + dirn * min(max_step, remaining))
    done = ((1 if virtual_elbow(p, q1_new, L1) >= 0.0 else -1) == new_branch
            and abs(wrap(q1_goal - q1_new)) < 1e-4)
    return q1_new, done


def plan_transit(p, q1s, q1g, new_branch, L1, cx, cy, yaw, min_dist, max_dist, allow_fold=True,
                 n=60):
    """팔꿈치 전환 경로 선택: 펴는 쪽 / 접는 쪽 중 관절 총 이동량(|dq1| + |dq2|)이 작은 쪽.

    두 경로 모두 마커를 영상 중앙에 둔 채 q1 을 돌리는 경로(centered_from_q1)다.
      펴는 쪽: 거리가 줄어듦 -> 최소 거리 >= min_dist 일 때만
      접는 쪽: 거리가 늘어남, q2 가 +-180 도를 지남 -> 최대 거리 <= max_dist, allow_fold 일 때만
    반환: {'fold', 'travel', 'dmin', 'dmax'} 또는 None (가능한 경로 없음)
    """
    alpha = math.atan2(p[1], p[0])
    best = None
    for fold in ((False, True) if allow_fold else (False,)):
        via = alpha + (math.pi if fold else 0.0)
        to_via = wrap(via - q1s)
        dirn = 1.0 if to_via >= 0.0 else -1.0
        total = abs(to_via) + max(wrap(q1g - via) * dirn, 0.0)
        travel, prev, Ds = 0.0, None, []
        for s in np.linspace(0.0, 1.0, n + 1):
            q, D = centered_from_q1(p, q1s + dirn * total * s, L1, cx, cy, yaw)
            Ds.append(D)
            if prev is not None:
                travel += abs(wrap(q[0] - prev[0])) + abs(wrap(q[1] - prev[1]))
            prev = q
        ok = min(Ds) >= min_dist if not fold else max(Ds) <= max_dist
        if ok and (best is None or travel < best['travel']):
            best = {'fold': fold, 'travel': travel, 'dmin': min(Ds), 'dmax': max(Ds)}
    return best


class VisualServoNode(Node):
    def __init__(self):
        super().__init__('visual_servo')

        p = self.declare_parameter
        self.desired_distance = p('desired_distance', 0.30).value   # [m]
        self.max_joint_vel = p('max_joint_vel', 3.0).value  # [rad/s]
        self.gain = p('gain', 10.0).value                   # 목표각 추종 게인 [1/s]
        # 마커 추정 필터 (1: 필터 없음). 방향(좌우)은 픽셀 기반이라 정확 -> 빠르게 반영,
        # 거리는 PnP 추정이라 노이즈가 큼 -> 강하게 평활 (방향 1순위, 거리 2순위)
        self.filter_dir = p('filter_direction', 0.7).value
        self.filter_dist = p('filter_distance', 0.25).value
        # 거리 목표를 현재 거리 -> desired_distance 로 옮기는 속도 [m/s].
        # IK 해는 매 순간 마커를 세로선 위에 두므로 방향이 먼저 맞고 거리는 뒤따른다.
        self.distance_rate = p('distance_rate', 0.4).value
        # 거리와 마커 정면 각도(psi) 절충 비용 J = (dD/s_d)^2 + w*(psi/s_psi)^2
        #   facing_weight 0: 거리만 맞춤, 1: psi 10도 = 거리 5cm 와 같은 비중
        self.facing_weight = p('facing_weight', 1.0).value
        self.distance_scale = p('distance_scale', 0.05).value          # [m]
        self.facing_scale = math.radians(p('facing_scale_deg', 10.0).value)
        self.filter_facing = p('filter_facing', 0.3).value             # 법선 방향 필터
        self.d_min = p('distance_min', 0.15).value
        self.d_max = p('distance_max', 0.60).value
        # 거리 선택 방식: 'weighted' (가중합 J, [2.5]) / 'band' (거리 +-tol 안에서 psi 최소, [2.6])
        self.facing_mode = str(p('facing_mode', 'weighted').value).lower()
        self.band_tol = p('band_tol', 0.05).value                          # [m]
        self.band_deadband = math.radians(p('band_deadband_deg', 2.0).value)
        self.band_rate = p('band_rate', 0.05).value                        # [m/s]
        self.band_sing_margin = p('band_sing_margin', 0.35).value          # [rad]
        self.band_hyst = p('band_hyst', 0.01).value                        # [m]
        self.band_hyst_angle = math.radians(p('band_hyst_deg', 1.5).value)
        self.D_sel = None           # band 모드: 이전에 고른 거리 (히스테리시스)
        # 역기구학 두 해 중 사용할 해: 'positive'(초기 자세 q2=+90도 쪽), 'negative', 'nearest'
        elbow = str(p('elbow', 'positive').value).lower()
        self.branch = {'positive': 1, 'negative': -1}.get(elbow, 0)
        self.branch_param = self.branch
        # 팔꿈치 방향 전환 (켜면 추종 시작 시 현재 자세의 방향에서 시작해, 반대쪽이 더 평행하면 넘어감)
        self.elbow_switch = p('elbow_switch', True).value
        self.switch_th = math.radians(p('switch_deg', 25.0).value)  # 반대쪽이 이만큼 더 평행해야
        self.switch_hold = p('switch_hold', 1.0).value              # 그 상태가 이 시간 이상 [s]
        self.transit_rate = p('transit_rate', 0.5).value            # 전환 중 q1 회전 속도 [rad/s]
        self.transit_min_dist = p('transit_min_dist', 0.08).value   # 펴는 쪽 전환 최소 거리 [m]
        self.transit_max_dist = p('transit_max_dist', 0.60).value   # 접는 쪽 전환 최대 거리 [m]
        self.transit_allow_fold = p('transit_allow_fold', True).value  # 접는 쪽 경로 허용
        self.better_since = None    # 반대쪽이 더 평행해진 시각
        self.transit = None         # 전환 중 상태 {'branch', 'q1', 'D'}
        self.deadband = p('deadband', 0.008).value          # 목표각 오차 무시 범위 [rad]
        # 마커를 마지막으로 본 뒤 marker_timeout 동안은 마지막으로 확인한 위치(base 좌표)로 계속
        # 추종하고, 그 시간 동안 한 번도 못 찾으면 정지한다. 영상 블러 등으로 한두 프레임씩
        # 놓쳐도 멈췄다 출발하지 않게 한다. (마커 위치는 base 좌표라 팔이 움직여도 어긋나지 않음)
        self.marker_timeout = p('marker_timeout', 0.5).value  # [s]
        # (호환용) > 0 이면 인식 실패가 lost_frames 프레임 연속일 때 즉시 정지 (예전 동작: 1)
        self.lost_frames = p('lost_frames', 0).value
        # 목표각이 실제 관절각보다 앞설 수 있는 최대값 [rad].
        # 작을수록 정지 명령 후 로봇이 덜 미끄러지고, 클수록 빠르게 움직인다.
        self.max_lead = p('max_lead', 0.8).value
        self.state_timeout = p('state_timeout', 0.5).value    # [s]
        self.rate = p('rate', 20.0).value                   # [Hz]
        # 관절 제한 (기본: 없음). use_joint_limits:=true 면 아래 범위 적용
        self.use_joint_limits = p('use_joint_limits', False).value
        if self.use_joint_limits:
            self.q1_lim = (p('q1_min', -1.57).value, p('q1_max', 1.57).value)
            self.q2_lim = (p('q2_min', -2.4).value, p('q2_max', 2.4).value)
        else:
            # angle_limit > 0 이면 +-angle_limit 로 제한 (기본 0: 제한 없음).
            # +-pi 를 넘어갈 때 로봇이 떨면 angle_limit:=3.0 으로 경계를 막을 수 있다.
            a = p('angle_limit', 0.0).value
            lim = (-a, a) if a > 0 else (-math.inf, math.inf)
            self.q1_lim = lim
            self.q2_lim = lim
        # 두 번째 관절 접힘 제한 [rad] (0: 없음). 추종 중 이보다 더 접지 않고 거리를 양보한다.
        # 계획된 팔꿈치 전환(접는 쪽 경로) 중에는 적용하지 않는다.
        fold_lim = p('q2_fold_limit', 0.0).value
        if fold_lim > 0:
            self.q2_lim = (max(self.q2_lim[0], -fold_lim), min(self.q2_lim[1], fold_lim))
        # 특이점(팔이 완전히 접히거나 펴짐) 회피 여유 [rad]. 기본 0 = 회전 제한 없음.
        # 접힌 자세에서 떨면 0.2~0.3 으로 올린다.
        self.sing_margin = p('singularity_margin', 0.0).value  # 0: 제한 없음 (팔 완전히 접기/펴기 허용)
        # 로봇 / 카메라 장착 기하 (link2 좌표계 기준)
        self.L1 = p('link1_length', 0.143).value
        self.cam_x = p('camera_offset_x', 0.06).value
        self.cam_y = p('camera_offset_y', 0.05).value
        self.cam_yaw = p('camera_yaw', 0.0).value
        self.cam_z = p('camera_height', 0.20).value   # RViz 표시용 카메라 높이 [m]
        self.dry_run = p('dry_run', False).value

        self.q = None               # 연속 관절각 (+-pi 에서 잘리지 않음)
        self.q_raw_prev = None      # 보드가 보고한 직전 관절각 (-pi, pi]
        self.qvel = np.zeros(2)
        self.q_time = 0.0
        self.missed = 0             # 연속 인식 실패 프레임 수
        self.p_marker = None        # 필터된 마커 base 좌표 [x, y]
        self.marker_range = None    # 필터된 카메라-마커 거리 Z [m]
        self.normal_ang = None      # 마커 법선 방향 (base 수평면 각도, 필터됨)
        self.normal_time = 0.0
        self.psi = None             # 현재 목표 자세의 정면 각도 오차 [rad]
        self.D_eff = None           # 지금 IK 에 쓰는 거리 목표 (desired_distance 로 점진 이동)
        self.marker_y = 0.0         # 카메라 좌표계 Y (표시용 높이)
        self.marker_time = 0.0
        self.q_cmd = None
        self.q_goal = None
        self.tracking = False
        self.commanded = False
        self.last_log = 0.0

        self.create_subscription(Pose, '/aruco/pose', self.marker_callback, 10)
        self.create_subscription(Bool, '/aruco/detected', self.detected_callback, 10)
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.viz_pub = self.create_publisher(MarkerArray, '/visual_servo/markers', 10)
        self.dt = 1.0 / self.rate
        self.create_timer(self.dt, self.control_loop)
        # 실행 중 'ros2 param set /visual_servo <이름> <값>' 으로 바로 조정 가능한 값
        self.live_params = {
            'desired_distance': 'desired_distance', 'max_joint_vel': 'max_joint_vel',
            'gain': 'gain', 'max_lead': 'max_lead', 'distance_rate': 'distance_rate',
            'filter_direction': 'filter_dir', 'filter_distance': 'filter_dist',
            'deadband': 'deadband', 'lost_frames': 'lost_frames',
            'marker_timeout': 'marker_timeout', 'singularity_margin': 'sing_margin',
            'facing_weight': 'facing_weight', 'distance_scale': 'distance_scale',
            'filter_facing': 'filter_facing', 'elbow_switch': 'elbow_switch',
            'transit_rate': 'transit_rate', 'facing_mode': 'facing_mode',
            'band_tol': 'band_tol', 'band_rate': 'band_rate',
        }
        self.add_on_set_parameters_callback(self.on_param_change)

        self.get_logger().info(
            f'Visual servo (IK) start: distance={self.desired_distance:.2f} m'
            + (' [DRY RUN - no commands sent]' if self.dry_run else ''))

    def choose_distance(self, branch=None, d_prev=None):
        """중앙 정렬을 지키는 자세들 중 고른 거리 D 와 그때의 psi.

        branch: 사용할 팔꿈치 해 (None 이면 현재 self.branch).
        d_prev: band 모드 히스테리시스용 이전 선택 거리.
        """
        branch = self.branch if branch is None else branch
        facing_ok = (self.facing_weight > 0 and self.normal_ang is not None
                     and time.monotonic() - self.normal_time < 0.5)
        if self.facing_mode == 'band':
            return self.choose_distance_band(branch, d_prev, facing_ok)
        if not facing_ok:
            return self.desired_distance, None
        want = self.normal_ang + math.pi        # 광축이 바라봐야 할 방향 (-n)
        best = None
        n = int(round((self.d_max - self.d_min) / 0.01))
        for i in range(n + 1):
            D = self.d_min + 0.01 * i
            sols, d_act, reachable = camera_ik_all(
                self.p_marker, D, self.L1, self.cam_x, self.cam_y, self.cam_yaw,
                self.q_cmd, self.sing_margin)
            if not reachable:
                continue
            q = near(pick_branch(sols, branch, self.q_cmd)[0], self.q_cmd)
            if not (self.q1_lim[0] <= q[0] <= self.q1_lim[1]
                    and self.q2_lim[0] <= q[1] <= self.q2_lim[1]):
                continue
            psi = wrap(q[0] + q[1] + self.cam_yaw - want)
            cost = (((D - self.desired_distance) / self.distance_scale) ** 2
                    + self.facing_weight * (psi / self.facing_scale) ** 2)
            if best is None or cost < best[0]:
                best = (cost, D, psi)
        if best is None:
            return self.desired_distance, None
        return best[1], best[2]

    def choose_distance_band(self, branch, d_prev, facing_ok):
        """[2.6] 거리 우선: D* +- band_tol 안에서 psi 가 작은 거리 (데드밴드 + 히스테리시스)."""
        D0, tol = self.desired_distance, self.band_tol
        d_prev = D0 if d_prev is None else d_prev
        want = self.normal_ang + math.pi if facing_ok else None
        n = int(round(2 * tol / 0.001))
        cands = [float(D) for D in np.linspace(D0 - tol, D0 + tol, n + 1)]
        if D0 - tol <= d_prev <= D0 + tol:
            cands.append(d_prev)    # 이전 선택도 후보 -> 변화가 없으면 정확히 그대로 유지

        def evaluate(D):
            """(cost, psi, safe) 또는 닿지 않으면 None."""
            if D <= 0.0:
                return None
            sols, _, ok = camera_ik_all(self.p_marker, D, self.L1, self.cam_x, self.cam_y,
                                        self.cam_yaw, self.q_cmd, 0.0)
            if not ok:
                return None
            q = near(pick_branch(sols, branch, self.q_cmd)[0], self.q_cmd)
            if not (self.q1_lim[0] <= q[0] <= self.q1_lim[1]
                    and self.q2_lim[0] <= q[1] <= self.q2_lim[1]):
                return None
            psi = None if want is None else wrap(q[0] + q[1] + self.cam_yaw - want)
            cost = 0.0 if psi is None else max(0.0, abs(psi) - self.band_deadband) ** 2
            g = abs(virtual_elbow(self.p_marker, q[0], self.L1))
            return cost, psi, self.band_sing_margin <= g <= math.pi - self.band_sing_margin

        best = best_sing = None
        for D in cands:
            e = evaluate(D)
            if e is None:
                continue
            # 각도가 충분히 작은 후보(비용 0)끼리는 D* 에 가장 가까운 것 (거리 우선).
            # 법선이 없으면 이전 선택 유지 (D* 로 끌려가지 않게)
            if want is None:
                key = (0.0, 0.0, abs(D - d_prev))
            else:
                key = (round(e[0], 12), round(abs(D - D0), 6), abs(D - d_prev))
            if e[2] and (best is None or key < best[0]):
                best = (key, D, e[1])
            if not e[2] and (best_sing is None or key < best_sing[0]):
                best_sing = (key, D, e[1])
        need_safe = best is not None      # 여유를 지키는 후보가 있었으면 이전 선택도 지켜야 함
        best = best or best_sing
        if best is not None and want is not None and D0 - tol <= d_prev <= D0 + tol:
            # 히스테리시스 (노이즈로 데드밴드 경계를 넘나들어도 거리가 따라 흔들리지 않게):
            #  - 이전 선택은 |psi| 가 데드밴드 + band_hyst_angle 을 넘을 때만 떠난다
            #  - 그 안이면, 각도 조건을 만족하면서 D* 에 band_hyst 이상 가까운 후보가 있을 때만 옮김
            e = evaluate(d_prev)
            prev_ok = (e is not None and (e[2] or not need_safe)
                       and abs(e[1]) <= self.band_deadband + self.band_hyst_angle)
            closer = (best[0][0] == 0.0
                      and abs(best[1] - D0) < abs(d_prev - D0) - self.band_hyst)
            if prev_ok and not closer:
                return d_prev, e[1]
        if best is not None:
            return best[1], best[2]
        # 범위 안은 닿지 않음 -> 거리 우선: 닿는 거리 중 D* 에 가장 가까운 것
        grid = np.arange(self.d_min, self.d_max + 1e-9, 0.005)
        for D in sorted(grid, key=lambda D: abs(D - D0)):
            e = evaluate(float(D))
            if e is not None:
                return float(D), e[1]
        return D0, None

    def on_param_change(self, params):
        for prm in params:
            attr = self.live_params.get(prm.name)
            if attr is not None:
                setattr(self, attr, prm.value)
                self.get_logger().info(f'param {prm.name} = {prm.value}')
        return SetParametersResult(successful=True)

    # ---------------- 콜백 ----------------
    def state_callback(self, msg):
        q_raw = np.array([msg.qpos1, msg.qpos2], dtype=float)
        if self.q_raw_prev is None or self.q is None:
            self.q = q_raw.copy()
        else:
            # +-pi 에서 잘린 측정값을 이어 붙여 연속 각도로 (3.10 -> -3.10 이면 +0.08)
            self.q = self.q + np.array([wrap(q_raw[0] - self.q_raw_prev[0]),
                                        wrap(q_raw[1] - self.q_raw_prev[1])])
        self.q_raw_prev = q_raw
        self.qvel = np.array([msg.qvel1, msg.qvel2], dtype=float)
        if not np.all(np.isfinite(self.qvel)):
            self.qvel = np.zeros(2)
        self.q_time = time.monotonic()

    def clip_q(self, q):
        """목표각을 관절 제한 안으로 (기본: 제한 없음). 접는 쪽 전환 중에는 q2 를 자르지 않는다."""
        if self.transit is not None and self.transit.get('fold'):
            return np.array([np.clip(q[0], *self.q1_lim), q[1]])
        return np.array([np.clip(q[0], *self.q1_lim), np.clip(q[1], *self.q2_lim)])

    def estimate_q(self):
        """지금 이 순간의 실제 관절각 추정 (마지막 측정 + 속도 x 경과시간), 범위 안으로."""
        age = min(time.monotonic() - self.q_time, 0.15)
        return self.clip_q(self.q + self.qvel * age)

    def detected_callback(self, msg):
        if msg.data:
            self.missed = 0
            return
        self.missed += 1
        if self.lost_frames > 0 and self.missed >= self.lost_frames and self.tracking:
            self.stop_now('Marker lost')

    def marker_fresh(self, now):
        """추종을 계속해도 되는지: 마지막으로 본 지 marker_timeout 이내 (+ 호환용 lost_frames)."""
        return (self.p_marker is not None
                and now - self.marker_time < self.marker_timeout
                and (self.lost_frames <= 0 or self.missed < self.lost_frames))

    def stop_now(self, reason):
        """추종을 멈추고 로봇을 지금 위치에 즉시 정지시킨다."""
        self.tracking = False
        self.better_since = None
        if self.q is None:
            self.transit = None
            return
        # 정지 자세는 전환을 취소하기 전에 계산 (접는 쪽 전환 중이면 q2 를 제한으로 자르지 않고
        # 지금 자세 그대로 멈춤)
        self.q_cmd = self.estimate_q()
        self.transit = None         # 전환 중이었으면 취소 (다시 찾으면 그때 자세에서 판단)
        self.publish(self.q_cmd)    # 타이머를 기다리지 않고 바로 정지 명령
        self.get_logger().warning(f'{reason} -> STOP at q=({self.q_cmd[0]:+.3f},{self.q_cmd[1]:+.3f})')

    def marker_callback(self, msg):
        X, Z = msg.position.x, msg.position.z
        if self.q is None or not (math.isfinite(X) and math.isfinite(Z)) or Z <= 0.0:
            return
        # [1] 순기구학으로 마커의 base 좌표 계산
        o, d, x = camera_fk(self.q[0], self.q[1], self.L1, self.cam_x, self.cam_y, self.cam_yaw)
        p_new = o + X * x + Z * d
        now = time.monotonic()
        if self.p_marker is None or not self.tracking or now - self.marker_time > self.marker_timeout:
            self.p_marker = p_new       # 다시 보이기 시작하면 필터 초기화 (이전 위치 무시)
            self.marker_range = Z
        else:
            # 변화량을 시선 방향(거리)과 수직 방향(좌우 방향)으로 나눠 다른 가중치로 반영
            los = p_new - o
            los /= max(float(np.linalg.norm(los)), 1e-6)
            delta = p_new - self.p_marker
            d_par = float(delta @ los) * los        # 거리 성분
            d_perp = delta - d_par                  # 방향 성분
            self.p_marker = self.p_marker + self.filter_dir * d_perp + self.filter_dist * d_par
            self.marker_range += self.filter_dist * (Z - self.marker_range)
        self.marker_y = msg.position.y
        self.marker_time = now

        # 마커 법선 (정면 각도용). n_z > -0.2 면 뒤집힌 해이거나 너무 비스듬 -> 무시
        n = marker_normal(msg.orientation.x, msg.orientation.y,
                          msg.orientation.z, msg.orientation.w)
        if n is not None and n[2] < -0.2:
            n_w = n[0] * x + n[2] * d           # base 수평면으로
            ang = math.atan2(n_w[1], n_w[0])
            if self.normal_ang is None or now - self.normal_time > 0.5:
                self.normal_ang = ang
            else:
                self.normal_ang += self.filter_facing * wrap(ang - self.normal_ang)
            self.normal_time = now

    # ---------------- 제어 루프 ----------------
    def control_loop(self):
        now = time.monotonic()
        if self.q is None or now - self.q_time > self.state_timeout:
            self.log_throttled('Waiting for robot_state... (serial_node / port 확인)')
            return
        if self.q_cmd is None:
            self.q_cmd = self.q.copy()

        marker_ok = self.marker_fresh(now)
        if not marker_ok:
            if self.tracking:
                self.stop_now('Marker timeout')
            # 정지 명령은 stop_now() 에서 한 번만 보낸다. serial_node 가 마지막 목표를
            # 계속 반복 전송하므로 여기서 다시 보내지 않는다 (보드 리셋 후 예전 자세로
            # 끌려가지 않게).
            self.log_throttled('Waiting for marker...')
            return
        if not self.tracking:
            self.get_logger().info('Marker found -> tracking')
            self.q_cmd = self.estimate_q()
            self.D_eff = self.marker_range   # 거리는 지금 거리에서 시작 (방향부터 맞춤)
            self.D_sel = None
            self.tracking = True
            if self.elbow_switch or self.branch_param == 0:
                # 지금 자세의 팔꿈치 방향에서 시작 (반대 해로 가며 팔을 크게 휘두르지 않게)
                g = virtual_elbow(self.p_marker, self.q_cmd[0], self.L1)
                self.branch = 1 if g >= 0.0 else -1

        if self.missed > 0:
            self.log_throttled(
                f'Marker not seen {now - self.marker_time:.2f}s -> tracking last position',
                period=0.25)
        # 거리 목표: 거리 + 정면 각도 절충 (2순위). 천천히 이동 -> 방향(중앙)이 먼저 맞음
        D_target, self.psi = self.choose_distance(d_prev=self.D_sel)
        self.D_sel = D_target
        rate = self.distance_rate
        if (self.facing_mode == 'band'
                and abs(self.D_eff - self.desired_distance) <= self.band_tol + 1e-6):
            rate = self.band_rate           # 범위 안: 천천히 (각도 노이즈 평균화)
        step = rate * self.dt
        self.D_eff += float(np.clip(D_target - self.D_eff, -step, step))

        if self.transit is not None:
            # [2.7] 팔꿈치 전환 중: 마커를 중앙에 둔 채 q1 을 돌려 반대쪽으로
            q_goal, D = self.transit_goal()
            ok = False
        else:
            # [2] 역기구학으로 목표 관절각 (마커를 세로선 위, 거리 D_eff 에)
            q_goal, D, ok = camera_ik_limited(
                self.p_marker, self.D_eff, self.L1,
                self.cam_x, self.cam_y, self.cam_yaw, self.q_cmd, self.q1_lim, self.q2_lim,
                branch=self.branch, margin=self.sing_margin)
            self.D_eff = D                  # 닿지 않는 거리면 가능한 거리로 (적분 누적 방지)
            self.consider_switch(now)
        reachable = ok and abs(D - self.desired_distance) < 0.005
        self.q_goal = q_goal

        # [3] 속도 제한을 두고 목표각으로 이동
        err = q_goal - self.q_cmd
        err[np.abs(err) < self.deadband] = 0.0
        q_dot = self.gain * err
        peak = np.max(np.abs(q_dot))
        if peak > self.max_joint_vel:
            q_dot *= self.max_joint_vel / peak
        q_new = self.q_cmd + q_dot * self.dt
        # 실제 위치보다 max_lead 이상 앞서지 않게 (정지 시 미끄러짐 감소).
        # 목표·측정 모두 범위 안이므로 단순 차이 = 보드가 보는 오차.
        q_est = self.estimate_q()
        self.q_cmd = self.clip_q(q_est + np.clip(q_new - q_est, -self.max_lead, self.max_lead))

        self.publish(self.q_cmd)
        self.commanded = True
        self.publish_viz(D)
        self.log_throttled(
            f'marker base=({self.p_marker[0]:+.3f},{self.p_marker[1]:+.3f}) '
            f'| IK goal q=({q_goal[0]:+.3f},{q_goal[1]:+.3f})'
            f' D={D:.2f}{"" if reachable else f"->{self.desired_distance:.2f}"}'
            f'{"" if self.psi is None else f" psi={math.degrees(self.psi):+.0f}deg"}'
            f' elbow={self.branch:+d}{" SWITCHING" if self.transit is not None else ""} '
            f'| q=({self.q[0]:+.3f},{self.q[1]:+.3f}) cmd=({self.q_cmd[0]:+.3f},{self.q_cmd[1]:+.3f})')

    def consider_switch(self, now):
        """반대쪽 팔꿈치 해가 switch_deg 이상 더 평행한 상태가 switch_hold 동안 이어지면 전환 시작."""
        if not self.elbow_switch or self.psi is None or self.branch == 0:
            self.better_since = None
            return
        if self.missed > 0:
            return                  # 마커를 놓친 동안은 전환 판단 보류
        other = -self.branch
        D_o, psi_other = self.choose_distance(branch=other)
        plan = None
        if psi_other is not None and abs(self.psi) - abs(psi_other) > self.switch_th:
            sols, _, _ = camera_ik_all(self.p_marker, D_o, self.L1, self.cam_x, self.cam_y,
                                       self.cam_yaw, self.q_cmd, 0.0)
            q1g = pick_branch(sols, other, self.q_cmd)[0][0]
            plan = plan_transit(self.p_marker, wrap(float(self.q_cmd[0])), q1g, other,
                                self.L1, self.cam_x, self.cam_y, self.cam_yaw,
                                self.transit_min_dist, self.transit_max_dist,
                                self.transit_allow_fold)
        better = plan is not None
        if not better:
            self.better_since = None
            return
        if self.better_since is None:
            self.better_since = now
            return
        if now - self.better_since >= self.switch_hold:
            self.transit = {'branch': other, 'q1': wrap(float(self.q_cmd[0])),
                            'fold': plan['fold']}
            self.better_since = None
            self.get_logger().info(
                f'Elbow switch {self.branch:+d} -> {other:+d} via '
                f'{"fold" if plan["fold"] else "straight"} '
                f'(joint travel {math.degrees(plan["travel"]):.0f}deg, '
                f'D {plan["dmin"]:.2f}~{plan["dmax"]:.2f} m): '
                f'psi {math.degrees(self.psi):+.0f}deg -> {math.degrees(psi_other):+.0f}deg')

    def transit_goal(self):
        """전환 중 이번 주기의 목표 관절각 (마커는 계속 영상 좌우 중앙)."""
        tr = self.transit
        D_o, _ = self.choose_distance(branch=tr['branch'])
        sols, _, _ = camera_ik_all(self.p_marker, D_o, self.L1, self.cam_x, self.cam_y,
                                   self.cam_yaw, self.q_cmd, 0.0)
        q1_goal = pick_branch(sols, tr['branch'], self.q_cmd)[0][0]
        # 마커를 놓친 동안은 q1 진행을 멈춘다 (안 보이는 채로 팔을 펴며 크게 돌지 않게)
        step = 0.0 if self.missed > 0 else self.transit_rate * self.dt
        tr['q1'], done = transit_step(self.p_marker, tr['q1'], q1_goal, tr['branch'],
                                      step, self.L1, fold=tr.get('fold', False))
        q, D = centered_from_q1(self.p_marker, tr['q1'], self.L1,
                                self.cam_x, self.cam_y, self.cam_yaw)
        q = self.clip_q(near(q, self.q_cmd))
        if done:
            self.branch, self.transit = tr['branch'], None
            self.q_cmd = self.clip_q(self.q_cmd)   # 접는 쪽 전환이 끝나면 다시 접힘 제한 안으로
            self.D_sel = None
            self.D_eff = D                  # 새 쪽에서 지금 거리부터 이어서
            self.get_logger().info(f'Elbow switch done (elbow {self.branch:+d})')
        return q, D

    def publish(self, q):
        if self.dry_run:
            return
        msg = CMD()
        msg.xdes = 0.0
        msg.ydes = 0.0
        msg.q1des = float(q[0])
        msg.q2des = float(q[1])
        self.cmd_pub.publish(msg)

    def publish_viz(self, D):
        """RViz: 마커 위치(파랑), IK 목표 카메라 위치(초록), 목표 시선(노랑)."""
        stamp = self.get_clock().now().to_msg()
        z_marker = self.cam_z - self.marker_y
        o_goal, d_goal, _ = camera_fk(self.q_goal[0], self.q_goal[1],
                                      self.L1, self.cam_x, self.cam_y, self.cam_yaw)

        def mk(mid, mtype, rgb, scale):
            m = Marker()
            m.header.frame_id = 'world'
            m.header.stamp = stamp
            m.ns = 'visual_servo'
            m.id = mid
            m.type = mtype
            m.action = Marker.ADD
            m.scale.x, m.scale.y, m.scale.z = scale
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 1.0
            m.pose.orientation.w = 1.0
            m.lifetime.nanosec = int(0.5e9)
            return m

        aruco = mk(0, Marker.CUBE, (0.1, 0.3, 1.0), (0.06, 0.06, 0.06))
        aruco.pose.position = Point(x=float(self.p_marker[0]), y=float(self.p_marker[1]), z=z_marker)
        goal = mk(1, Marker.SPHERE, (0.1, 0.9, 0.1), (0.03, 0.03, 0.03))
        goal.pose.position = Point(x=float(o_goal[0]), y=float(o_goal[1]), z=self.cam_z)
        ray = mk(2, Marker.LINE_STRIP, (1.0, 0.9, 0.1), (0.005, 0.0, 0.0))
        ray.points = [goal.pose.position,
                      Point(x=float(o_goal[0] + D * d_goal[0]),
                            y=float(o_goal[1] + D * d_goal[1]), z=self.cam_z)]
        markers = [aruco, goal, ray]
        if self.normal_ang is not None:
            # 마커 법선 (마커가 바라보는 방향, 빨강)
            arrow = mk(3, Marker.ARROW, (1.0, 0.2, 0.2), (0.008, 0.016, 0.02))
            arrow.points = [aruco.pose.position,
                            Point(x=float(self.p_marker[0] + 0.12 * math.cos(self.normal_ang)),
                                  y=float(self.p_marker[1] + 0.12 * math.sin(self.normal_ang)),
                                  z=z_marker)]
            markers.append(arrow)
        self.viz_pub.publish(MarkerArray(markers=markers))

    def log_throttled(self, text, period=0.5):
        now = time.monotonic()
        if now - self.last_log >= period:
            self.get_logger().info(text)
            self.last_log = now


def main(args=None):
    rclpy.init(args=args)
    node = VisualServoNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
