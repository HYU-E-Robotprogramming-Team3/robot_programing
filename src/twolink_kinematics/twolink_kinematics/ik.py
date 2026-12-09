"""카메라가 달린 2링크 팔의 역기구학.

ROS에 의존하지 않는 순수 계산 모듈이다.

마커를 광축 위(영상 좌우 중앙), 거리 D에 두려면
    p = L1 * [cos q1, sin q1] + R(q1 + q2) * (c + D * u)
를 만족해야 한다. 여기서 c는 link2 좌표계의 카메라 위치, u는 광축 방향이다.
v = c + D * u 를 길이 r2 = |v|, 각도 오프셋 b = atan2(vy, vx) 인 가상의 link2로 보면
일반적인 2링크 역기구학과 같아진다.
    cos(g) = (|p|^2 - L1^2 - r2^2) / (2 * L1 * r2)      (g: 가상 팔꿈치 각)
    q1 = atan2(py, px) - atan2(r2 * sin g, L1 + r2 * cos g)
    q2 = g - b
"""
import math

import numpy as np

from twolink_kinematics.arm_model import wrap_angle


def camera_ik_all(p, distance, geometry, margin=0.0):
    """마커 위치 p를 카메라 정면 거리 distance에 두는 두 해(팔꿈치 +, -)를 구한다.

    가상 팔꿈치 각 |g|를 [margin, pi - margin]으로 제한해 특이점을 피한다.
    그 범위에서 distance를 만족할 수 없으면 경계의 g로 거리를 다시 계산한다.
    반환: ([q_plus, q_minus], 실제 거리, 도달 가능 여부). 관절각은 (-pi, pi] 범위이다.
    """
    L1 = geometry.link1_length
    rho = float(np.hypot(p[0], p[1]))
    c = np.array([geometry.camera_x, geometry.camera_y])
    u = np.array([math.cos(geometry.camera_yaw), math.sin(geometry.camera_yaw)])
    v = c + distance * u
    r2 = float(np.hypot(v[0], v[1]))
    cos_g = (rho * rho - L1 * L1 - r2 * r2) / (2.0 * L1 * r2)
    cos_lo, cos_hi = math.cos(math.pi - margin), math.cos(margin)
    reachable = cos_lo <= cos_g <= cos_hi
    if reachable:
        g0 = math.acos(cos_g)
    else:
        # 닿지 않거나 특이점이면 경계 팔꿈치 각에서 마커까지 닿는 거리로 바꾼다.
        g0 = math.acos(min(max(cos_g, cos_lo), cos_hi))
        r2 = -L1 * math.cos(g0) + math.sqrt(max(rho * rho - (L1 * math.sin(g0)) ** 2, 0.0))
        r2 = max(r2, float(np.hypot(*c)) + 1e-3)
        cu = float(c @ u)
        distance = -cu + math.sqrt(max(cu * cu - float(c @ c) + r2 * r2, 0.0))
        v = c + distance * u
        r2 = float(np.hypot(v[0], v[1]))
        g0 = math.acos(min(max((rho * rho - L1 * L1 - r2 * r2) / (2.0 * L1 * r2), -1.0), 1.0))
    b = math.atan2(v[1], v[0])
    solutions = []
    for g in (g0, -g0):
        q1 = math.atan2(p[1], p[0]) - math.atan2(r2 * math.sin(g), L1 + r2 * math.cos(g))
        solutions.append(np.array([wrap_angle(q1), wrap_angle(g - b)]))
    return solutions, distance, reachable


def camera_ik_offset(p, lateral, depth, geometry):
    """마커 위치 p를 카메라 좌표 (오른쪽으로 lateral, 앞으로 depth)에 두는 두 해(팔꿈치 +, -)를 구한다.

    camera_ik_all과 달리 마커가 광축에서 옆으로 벗어난 자세를 구할 수 있다.
    v = c + depth * u + lateral * (u를 오른쪽으로 90도 돌린 방향) 을 가상의 link2로 본다.
    닿지 않으면 빈 목록을 반환한다. 관절각은 (-pi, pi] 범위이다.
    """
    L1 = geometry.link1_length
    rho = float(np.hypot(p[0], p[1]))
    yaw = geometry.camera_yaw
    v = (np.array([geometry.camera_x, geometry.camera_y])
         + depth * np.array([math.cos(yaw), math.sin(yaw)])
         + lateral * np.array([math.sin(yaw), -math.cos(yaw)]))
    r2 = float(np.hypot(v[0], v[1]))
    cos_g = (rho * rho - L1 * L1 - r2 * r2) / (2.0 * L1 * r2)
    if abs(cos_g) > 1.0:
        return []
    g0 = math.acos(cos_g)
    b = math.atan2(v[1], v[0])
    solutions = []
    for g in (g0, -g0):
        q1 = math.atan2(p[1], p[0]) - math.atan2(r2 * math.sin(g), L1 + r2 * math.cos(g))
        solutions.append(np.array([wrap_angle(q1), wrap_angle(g - b)]))
    return solutions


def near(q, q_ref):
    """같은 자세를 나타내는 각도 표현 중 q_ref에 가장 가까운 것을 고른다 (2*pi 점프 방지)."""
    return np.array([q_ref[0] + wrap_angle(q[0] - q_ref[0]),
                     q_ref[1] + wrap_angle(q[1] - q_ref[1])])


def pick_branch(solutions, branch):
    """역기구학의 두 해 중 하나를 고른다. branch가 +1이면 팔꿈치 + 해, -1이면 - 해."""
    return solutions[0] if branch > 0 else solutions[1]


def virtual_elbow(p, q1, link1_length):
    """가상 팔꿈치 각 g: link1 방향과 joint2에서 마커를 향하는 방향 사이의 각.

    g >= 0 이면 팔꿈치 + 해, g < 0 이면 - 해에 해당한다.
    """
    vx = p[0] - link1_length * math.cos(q1)
    vy = p[1] - link1_length * math.sin(q1)
    return wrap_angle(math.atan2(vy, vx) - q1)
