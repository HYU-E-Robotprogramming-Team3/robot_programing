"""거리 선택 band 모드 ([2.6]): 거리 D* +- tol 안에서 psi 최소, 데드밴드 + 히스테리시스."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from twolink_control.visual_servo import (
    VisualServoNode, camera_fk, camera_ik_all, near, pick_branch, virtual_elbow, wrap)

L1, CX, CY, YAW = 0.143, 0.06, 0.05, 0.0
rng = np.random.default_rng(1)


def make(p, normal_ang, q_cmd, D0=0.30, tol=0.05):
    return SimpleNamespace(
        desired_distance=D0, band_tol=tol, normal_ang=normal_ang, p_marker=np.asarray(p),
        L1=L1, cam_x=CX, cam_y=CY, cam_yaw=YAW, q_cmd=np.asarray(q_cmd, dtype=float),
        q1_lim=(-math.inf, math.inf), q2_lim=(-math.inf, math.inf),
        band_deadband=math.radians(2.0), band_sing_margin=0.35, band_hyst=0.01,
        band_hyst_angle=math.radians(1.5),
        d_min=0.15, d_max=0.60)


def choose(node, branch=1, d_prev=None, facing_ok=True):
    return VisualServoNode.choose_distance_band(node, branch, d_prev, facing_ok)


def exact_marker(q, D):
    """자세 q 에서 정면 D 에 평행하게 놓인 마커 (p, 법선 방향)."""
    o, d, _ = camera_fk(q[0], q[1], L1, CX, CY, YAW)
    return o + D * d, math.atan2(-d[1], -d[0])


def psi_at(node, D, branch):
    sols, _, ok = camera_ik_all(node.p_marker, D, L1, CX, CY, YAW, node.q_cmd, 0.0)
    if not ok:
        return None, None
    q = near(pick_branch(sols, branch, node.q_cmd)[0], node.q_cmd)
    return wrap(q[0] + q[1] + YAW - node.normal_ang - math.pi), q


@pytest.mark.parametrize('i', range(40))
def test_stays_in_band_and_minimizes_psi(i):
    q = np.array([rng.uniform(-1.0, 1.0), rng.uniform(0.6, 2.0)])
    p, n_ang = exact_marker(q, rng.uniform(0.27, 0.33))
    node = make(p, n_ang + math.radians(rng.uniform(-20, 20)), q)
    D, psi = choose(node)
    assert abs(D - 0.30) <= 0.05 + 1e-9
    best = None   # brute force: 범위 안, 특이점 여유 지키는 거리 중 데드밴드 초과량 최소
    for Dc in np.linspace(0.25, 0.35, 1001):
        ps, qc = psi_at(node, Dc, 1)
        if ps is None or not 0.35 <= abs(virtual_elbow(p, qc[0], L1)) <= math.pi - 0.35:
            continue
        v = max(0.0, abs(ps) - math.radians(2.0))
        best = v if best is None else min(best, v)
    if best is not None:
        assert max(0.0, abs(psi) - math.radians(2.0)) <= best + math.radians(0.3)


def test_small_angle_noise_does_not_move_distance():
    q = np.array([0.2, 1.3])
    p, n_ang = exact_marker(q, 0.30)            # D=0.30 에서 정확히 평행
    node = make(p, n_ang, q)
    D0, _ = choose(node)
    for _ in range(50):                          # 법선 +-1.5도 노이즈 (데드밴드 2도)
        node.normal_ang = n_ang + math.radians(rng.uniform(-1.5, 1.5))
        D, _ = choose(node, d_prev=D0)
        assert D == pytest.approx(D0, abs=1e-12)


def test_no_facing_holds_previous_distance():
    q = np.array([0.2, 1.3])
    p, n_ang = exact_marker(q, 0.30)
    node = make(p, None, q)
    D, psi = choose(node, d_prev=0.33, facing_ok=False)
    assert D == pytest.approx(0.33) and psi is None


def test_out_of_reach_falls_back_to_nearest_reachable_distance():
    node = make(np.array([0.60, 0.0]), math.pi, np.array([0.0, 0.3]))
    D, _ = choose(node)
    sols, _, ok = camera_ik_all(node.p_marker, D, L1, CX, CY, YAW, None, 0.0)
    assert ok and D > 0.35          # 범위(0.25~0.35)로는 안 닿아 더 먼 거리로 (거리 우선)


def test_prefers_target_distance_but_with_hysteresis():
    q = np.array([0.2, 1.3])
    p, n_ang = exact_marker(q, 0.30)            # D=0.30 에서 평행 → 0.30 근처 넓은 범위가 데드밴드 안
    node = make(p, n_ang, q)
    D, _ = choose(node, d_prev=0.305)           # 이전 0.305: D* 에 1 cm 이상 안 가까워짐 → 유지
    assert D == pytest.approx(0.305)
    D, _ = choose(node, d_prev=0.34)            # 이전 0.34: 0.30 쪽이 4 cm 가까움 → 옮김
    assert abs(D - 0.30) < abs(0.34 - 0.30) - 0.01


def test_angle_hysteresis_keeps_previous_distance_near_deadband_edge():
    q = np.array([0.2, 1.3])
    p, n_ang = exact_marker(q, 0.30)
    node = make(p, n_ang + math.radians(2.8), q)   # D*=0.30 에서 |psi| 약 2.8도: 데드밴드(2) 밖, +1.5 안
    D, psi = choose(node, d_prev=0.30)
    assert D == pytest.approx(0.30)               # 이전 선택 유지
    node.normal_ang = n_ang + math.radians(6.0)   # 3.5도를 확실히 넘으면 떠남
    D, psi = choose(node, d_prev=0.30)
    assert D != pytest.approx(0.30)
