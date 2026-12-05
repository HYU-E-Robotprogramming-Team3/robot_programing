"""시작할 때 팔을 한 바퀴 돌려 주변을 스캔하는 순서 계산 (3DGS 맵 만들기용).

ROS에 의존하지 않는 순수 계산 모듈이다. 시각은 모두 호출하는 쪽에서 넘겨받는다.

동작 순서
1. STRAIGHTEN: 관절1은 그대로, 관절2를 0으로 편다.
2. SWEEP:      관절1을 direction 방향으로 한 바퀴(2*pi) 돌린다.
3. RETURN:     관절2를 시작할 때의 각도로 되돌린다 (처음 팔 모양).
4. DONE:       관절1은 "시작 + 한 바퀴" 자리에 그대로 둔다. 같은 방향이라 되감지 않는다.

관절각은 tracker.py와 같이 +-pi에서 끊기지 않게 이어 붙인 연속값으로 다루고 명령도 연속값으로 보낸다.
명령은 실제 관절각보다 max_lead 이상 앞서지 않는다. 로봇이 못 따라오면 목표 진행을 멈추고 기다린다.
"""
import math
from dataclasses import dataclass

import numpy as np

from twolink_kinematics.arm_model import wrap_angle

WAIT, STRAIGHTEN, SWEEP, RETURN, DONE = 'wait', 'straighten', 'sweep', 'return', 'done'


@dataclass
class ScanConfig:
    sweep_speed: float = 0.15     # 관절1 회전 속도 [rad/s] (3DGS 키프레임 한계 0.3보다 느리게)
    joint2_speed: float = 0.3     # 관절2 펴기/굽히기 속도 [rad/s]
    direction: float = 1.0        # +1: 반시계(위에서 볼 때), -1: 시계
    turns: float = 1.0            # 회전 수
    max_lead: float = 0.3         # 명령이 실제 관절각보다 앞설 수 있는 최대값 [rad]
    tolerance: float = 0.05       # 단계 목표에 도착했다고 보는 오차 [rad]
    settle_timeout: float = 5.0   # 목표를 다 보낸 뒤 이 시간 안에 도착 못 하면 경고하고 다음 단계로 [s]
    state_timeout: float = 0.5    # 로봇 상태가 이 시간 동안 없으면 명령 중단 [s]


class Scanner:
    def __init__(self, config=None):
        self.config = config or ScanConfig()
        self.q = None            # 연속 관절각
        self.q_raw_prev = None
        self.q_time = None
        self.q_start = None      # 시작 자세 (연속값)
        self.phase = WAIT
        self.ref = None          # 진행 중인 목표 (연속값)
        self.goal = None         # 이번 단계의 최종 목표
        self.ramp_done_time = None
        self.warnings = []       # 노드가 로그로 꺼내 가는 경고

    # ---------------- 입력 ----------------
    def update_state(self, q1, q2, now):
        q_raw = np.array([q1, q2], dtype=float)
        if not np.all(np.isfinite(q_raw)):
            return
        if self.q is None:
            self.q = q_raw.copy()
        else:
            self.q = self.q + np.array([wrap_angle(q_raw[0] - self.q_raw_prev[0]),
                                        wrap_angle(q_raw[1] - self.q_raw_prev[1])])
        self.q_raw_prev = q_raw
        self.q_time = now

    # ---------------- 계산 ----------------
    def _begin(self, phase, goal):
        self.phase = phase
        self.goal = np.asarray(goal, dtype=float)
        self.ramp_done_time = None

    def _advance(self, now):
        if self.phase == STRAIGHTEN:
            self._begin(SWEEP, [self.q_start[0] + self.config.direction * self.config.turns * 2 * math.pi, 0.0])
        elif self.phase == SWEEP:
            self._begin(RETURN, [self.goal[0], self.q_start[1]])
        elif self.phase == RETURN:
            self.phase = DONE

    def step(self, now, dt):
        """반환: 보낼 관절 명령 [q1des, q2des], 보낼 것이 없으면 None (DONE 이후 포함)."""
        cfg = self.config
        if self.phase == DONE:
            return None
        if self.q is None or now - self.q_time > cfg.state_timeout:
            return None
        if self.phase == WAIT:
            self.q_start = self.q.copy()
            self.ref = self.q.copy()
            self._begin(STRAIGHTEN, [self.q_start[0], 0.0])

        speed = np.array([cfg.sweep_speed, cfg.joint2_speed])
        delta = self.goal - self.ref
        move = np.clip(delta, -speed * dt, speed * dt)
        # 로봇이 늦으면 목표 진행을 멈춘다 (명령이 실제보다 max_lead 이상 앞서지 않게).
        before, after = np.abs(self.ref - self.q), np.abs(self.ref + move - self.q)
        move[(after > cfg.max_lead) & (after > before)] = 0.0
        self.ref = self.ref + move

        if np.all(np.abs(self.goal - self.ref) < 1e-9):
            if self.ramp_done_time is None:
                self.ramp_done_time = now
            arrived = np.all(np.abs(self.goal - self.q) < cfg.tolerance)
            if arrived or now - self.ramp_done_time > cfg.settle_timeout:
                if not arrived:
                    self.warnings.append(
                        f'{self.phase}: not settled within {cfg.settle_timeout:.0f}s '
                        f'(q={self.q[0]:+.3f},{self.q[1]:+.3f} goal={self.goal[0]:+.3f},{self.goal[1]:+.3f})')
                self._advance(now)
                if self.phase == DONE:
                    return self.ref.copy()  # 마지막으로 최종 자세를 한 번 더 보낸다
        return self.ref.copy()

    def progress(self):
        """SWEEP 진행률 [0, 1]."""
        if self.phase in (WAIT, STRAIGHTEN):
            return 0.0
        if self.phase != SWEEP:
            return 1.0
        total = self.config.turns * 2 * math.pi
        return float(min(abs(self.ref[0] - self.q_start[0]) / total, 1.0))
