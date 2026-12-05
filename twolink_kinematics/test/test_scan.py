import math

import numpy as np

from twolink_kinematics.arm_model import wrap_angle
from twolink_kinematics.scan import DONE, RETURN, STRAIGHTEN, SWEEP, ScanConfig, Scanner


def simulate(q_start, config=None, follow=8.0, wrap_report=True, t_max=200.0, dt=0.05):
    """로봇이 명령을 1차 지연(follow [1/s])으로 따라가는 상황을 흉내 낸다."""
    s = Scanner(config)
    q = np.array(q_start, dtype=float)   # 실제 (연속) 관절각
    t, log = 0.0, []
    cmd = None
    while t < t_max:
        report = [wrap_angle(v) for v in q] if wrap_report else list(q)
        s.update_state(report[0], report[1], t)
        out = s.step(t, dt)
        if out is not None:
            cmd = out
        log.append((s.phase, q.copy(), None if out is None else out.copy()))
        if s.phase == DONE:
            break
        if cmd is not None:
            q = q + (cmd - q) * min(follow * dt, 1.0)
        t += dt
    return s, q, log, t


def test_full_scan_returns_to_initial_shape_after_one_turn():
    start = [0.4, math.pi / 2]           # 'ㄱ' 모양
    s, q, log, _ = simulate(start)
    assert s.phase == DONE
    # 관절1은 같은 방향으로 한 바퀴 더 간 자리 (되감지 않음), 관절2는 처음 각도
    assert abs(s.ref[0] - (start[0] + 2 * math.pi)) < 1e-6
    assert abs(s.ref[1] - start[1]) < 1e-6
    assert abs(q[0] - (start[0] + 2 * math.pi)) < 0.06 and abs(q[1] - start[1]) < 0.06


def test_phases_in_order_and_joint2_straight_while_sweeping():
    s, _, log, _ = simulate([-2.5, -1.2])
    phases = [p for p, _, _ in log]
    order = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
    assert order == [STRAIGHTEN, SWEEP, RETURN, DONE]
    sweep_cmds = [c for p, _, c in log if p == SWEEP and c is not None]
    assert max(abs(c[1]) for c in sweep_cmds) < 1e-6          # 스캔 중에는 관절2를 편 상태
    q1_cmds = [c[0] for c in sweep_cmds]
    assert all(b >= a - 1e-9 for a, b in zip(q1_cmds, q1_cmds[1:]))   # 한 방향으로만 돈다


def test_command_never_runs_far_ahead_and_speed_limited():
    cfg = ScanConfig()
    _, _, log, _ = simulate([0.0, 1.0], config=cfg, follow=2.0)
    prev = None
    for _, q, c in log:
        if c is None:
            continue
        assert np.all(np.abs(c - q) <= cfg.max_lead + 1e-6)
        if prev is not None:
            assert abs(c[0] - prev[0]) <= cfg.sweep_speed * 0.05 + 1e-9
        prev = c


def test_stuck_robot_pauses_the_sweep():
    s = Scanner()
    for i in range(400):                 # 로봇이 전혀 움직이지 않는다
        s.update_state(0.0, 0.0, i * 0.05)
        out = s.step(i * 0.05, 0.05)
    assert s.phase == SWEEP
    assert abs(out[0]) <= s.config.max_lead + 1e-9


def test_counter_clockwise_and_clockwise():
    s, _, _, _ = simulate([1.0, 0.0], config=ScanConfig(direction=-1.0))
    assert abs(s.ref[0] - (1.0 - 2 * math.pi)) < 1e-6


def test_no_command_without_state_or_after_done():
    s = Scanner()
    assert s.step(0.0, 0.05) is None
    s, _, _, t = simulate([0.0, 0.5])
    s.update_state(*[wrap_angle(v) for v in s.ref], t + 0.1)
    assert s.step(t + 0.1, 0.05) is None
