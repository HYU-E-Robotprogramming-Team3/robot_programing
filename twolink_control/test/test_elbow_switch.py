"""팔꿈치 방향 전환 (visual_servo.py [2.7]) 의 순수 함수 검증. ROS 노드는 띄우지 않는다."""

import math

import numpy as np
import pytest

from twolink_control.visual_servo import (
    camera_fk, camera_ik_all, centered_from_q1, pick_branch, plan_transit, transit_feasible,
    transit_step, virtual_elbow, wrap)

L1, CX, CY, YAW = 0.143, 0.06, 0.05, 0.0   # visual_servo 기본 기하
rng = np.random.default_rng(0)


def view(q, p):
    """자세 q 에서 마커 p 가 보이는 (좌우 X, 거리 Z)."""
    o, d, x = camera_fk(q[0], q[1], L1, CX, CY, YAW)
    v = p - o
    return float(v @ x), float(v @ d)


def psi(q, n_ang):
    return wrap(q[0] + q[1] + YAW - (n_ang + math.pi))


def marker_facing_base(p, turn_deg):
    return math.atan2(-p[1], -p[0]) + math.radians(turn_deg)


@pytest.mark.parametrize('i', range(100))
def test_centered_from_q1_puts_marker_on_axis(i):
    p = np.array([rng.uniform(0.25, 0.5), rng.uniform(-0.2, 0.2)])
    q, D = centered_from_q1(p, rng.uniform(-math.pi, math.pi), L1, CX, CY, YAW)
    X, Z = view(q, p)
    assert X == pytest.approx(0.0, abs=1e-9)
    assert Z == pytest.approx(D, abs=1e-9)


@pytest.mark.parametrize('i', range(100))
def test_virtual_elbow_sign_matches_pick_branch(i):
    p = np.array([rng.uniform(0.3, 0.5), rng.uniform(-0.2, 0.2)])
    D = rng.uniform(0.15, 0.3)
    sols, _, ok = camera_ik_all(p, D, L1, CX, CY, YAW, None, 0.0)
    if not ok:
        return
    for branch in (1, -1):
        q = pick_branch(sols, branch, np.zeros(2))[0]
        assert (1 if virtual_elbow(p, q[0], L1) >= 0.0 else -1) == branch


@pytest.mark.parametrize('turn', [-25, -15, 15, 25])
def test_transit_keeps_marker_centered_and_reaches_other_branch(turn):
    p = np.array([0.38, 0.08])
    n_ang = marker_facing_base(p, turn)
    sols, _, ok = camera_ik_all(p, 0.25, L1, CX, CY, YAW, None, 0.0)
    assert ok
    q = {b: pick_branch(sols, b, np.zeros(2))[0] for b in (1, -1)}
    bad, good = sorted((1, -1), key=lambda b: -abs(psi(q[b], n_ang)))
    assert transit_feasible(p, L1, CX, CY, YAW, 0.08)
    q1, done, steps, direction = q[bad][0], False, 0, None
    while not done:
        q1_new, done = transit_step(p, q1, q[good][0], good, 0.02, L1)
        step = wrap(q1_new - q1)
        if abs(step) > 1e-9:  # 한 방향으로만 회전 (되돌아가지 않음)
            assert direction is None or np.sign(step) == direction
            direction = np.sign(step)
        q1 = q1_new
        qc, D = centered_from_q1(p, q1, L1, CX, CY, YAW)
        X, Z = view(qc, p)
        assert X == pytest.approx(0.0, abs=1e-9)     # 전환 내내 영상 좌우 중앙
        assert Z >= 0.08                             # 마커 앞 유지
        steps += 1
        assert steps < 500
    qc, _ = centered_from_q1(p, q1, L1, CX, CY, YAW)
    assert (1 if virtual_elbow(p, q1, L1) >= 0.0 else -1) == good
    assert abs(psi(qc, n_ang)) < abs(psi(q[bad], n_ang))


def test_transit_not_feasible_when_marker_close():
    assert not transit_feasible(np.array([0.22, 0.0]), L1, CX, CY, YAW, 0.08)


def branch_goals(p, D):
    sols, _, ok = camera_ik_all(p, D, L1, CX, CY, YAW, None, 0.0)
    assert ok
    return {b: pick_branch(sols, b, np.zeros(2))[0] for b in (1, -1)}


def plan(p, D, start, allow_fold=True):
    q = branch_goals(p, D)
    return plan_transit(p, q[start][0], q[-start][0], -start, L1, CX, CY, YAW, 0.08, 0.60,
                        allow_fold), q


def test_plan_prefers_straight_when_marker_far():
    pl, _ = plan(np.array([0.45 * math.cos(-0.7), 0.45 * math.sin(-0.7)]), 0.30, 1)
    assert pl is not None and not pl['fold']
    assert pl['dmin'] >= 0.08


def test_plan_prefers_fold_when_marker_close():
    pl, _ = plan(np.array([0.35, 0.0]), 0.30, 1)   # 펴는 쪽은 14 cm 까지 붙고 이동량도 큼
    assert pl is not None and pl['fold']
    assert pl['dmax'] <= 0.60
    pl_s, _ = plan(np.array([0.35, 0.0]), 0.30, 1, allow_fold=False)
    assert pl_s is not None and not pl_s['fold'] and pl_s['travel'] > pl['travel']


def test_plan_none_when_no_route_fits():
    # 아주 가까운 마커: 펴는 쪽은 카메라가 마커를 지나치고, 접는 쪽만 남음 → 접는 쪽 금지면 없음
    p = np.array([0.24, 0.0])
    q = branch_goals(p, 0.20)
    assert plan_transit(p, q[1][0], q[-1][0], -1, L1, CX, CY, YAW, 0.08, 0.60, False) is None


@pytest.mark.parametrize('start', [1, -1])
def test_fold_transit_keeps_marker_centered_and_moves_away(start):
    p = np.array([0.35, 0.05])
    q = branch_goals(p, 0.30)
    q1, done, n, Ds, q2s = q[start][0], False, 0, [], []
    while not done:
        q1, done = transit_step(p, q1, q[-start][0], -start, 0.02, L1, fold=True)
        qc, D = centered_from_q1(p, q1, L1, CX, CY, YAW)
        X, Z = view(qc, p)
        assert X == pytest.approx(0.0, abs=1e-9)      # 전환 내내 영상 좌우 중앙
        Ds.append(D)
        q2s.append(abs(qc[1]))
        n += 1
        assert n < 500
    assert min(Ds) >= 0.30 - 1e-3                      # 접는 쪽: 마커에서 멀어지기만 함
    assert max(q2s) > 2.9                              # q2 가 거의 180 도를 지남
    assert (1 if virtual_elbow(p, q1, L1) >= 0.0 else -1) == -start
