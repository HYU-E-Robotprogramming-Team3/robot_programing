"""마커 관측값으로 관절 목표를 계산하는 규칙.

ROS에 의존하지 않는 순수 계산 모듈이다. 추종 노드는 이 모듈의 함수만 호출하므로,
제어 방법을 바꿀 때는 이 파일만 고치면 된다.
"""
import math


def marker_bearing(marker_x, marker_z):
    """카메라 광축에서 마커까지의 수평 각도 [rad]. 마커가 영상 왼쪽에 있으면 양수이다."""
    return math.atan2(-marker_x, marker_z)


def compute_joint_target(q1_hold, q2, marker_x, marker_z, gain=0.5, max_step=0.2):
    """마커가 영상 중앙에 오도록 관절 목표를 계산한다.

    TODO(기구학 담당): 임시 규칙이다. 지금은 joint2만 돌려서 마커를 영상 중앙에
    맞추며, 거리 유지와 평행 정렬은 하지 않는다. 역기구학 풀이로 교체해야 한다.

    q1_hold: 유지할 joint1 목표 [rad]
    q2: 현재 joint2 각도 [rad]
    marker_x, marker_z: 카메라 좌표계의 마커 위치 [m]
    gain: 한 주기에 각도 오차를 줄이는 비율 (0~1)
    max_step: 한 주기에 바꿀 수 있는 최대 각도 [rad]
    반환: (q1des, q2des)
    """
    step = gain * marker_bearing(marker_x, marker_z)
    step = max(-max_step, min(max_step, step))
    return q1_hold, q2 + step
