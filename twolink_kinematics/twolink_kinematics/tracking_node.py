#!/usr/bin/env python3
"""마커 관측값과 로봇 상태를 받아 관절 목표를 발행하는 추종 노드.

구독: /aruco/marker (MarkerObservation), robot_state (XYpos)
발행: des_value (CMD)

계산 규칙은 tracker.py에 있고, 이 파일은 토픽 연결과 안전 처리만 맡는다.
"""
import math
import time

import rclpy
from rclpy.node import Node
from twolink_msgs.msg import CMD, MarkerObservation, XYpos

from twolink_kinematics.tracker import compute_joint_target


class TrackingNode(Node):
    def __init__(self):
        super().__init__('tracking_node')
        self.rate = self.declare_parameter('rate', 10.0).value                    # 명령 발행 주기 [Hz]
        self.marker_timeout = self.declare_parameter('marker_timeout', 0.5).value  # 마커 정보 유효 시간 [s]
        self.gain = self.declare_parameter('gain', 0.5).value
        self.max_step = self.declare_parameter('max_step', 0.2).value              # [rad]

        self.q = None             # 최근 관절각 (q1, q2)
        self.target = None        # 최근에 보낸 관절 목표 (q1des, q2des)
        self.marker = None        # 최근 마커 관측값
        self.marker_time = None   # 마커 관측값을 받은 시각 (이 PC의 시계)
        self.tracking = None      # 추종 중인지 여부 (상태가 바뀔 때만 로그를 남기려고 보관)

        self.create_subscription(MarkerObservation, '/aruco/marker', self.marker_callback, 10)
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.cmd_pub = self.create_publisher(CMD, 'des_value', 10)
        self.create_timer(1.0 / self.rate, self.control_step)
        self.get_logger().info(
            f'Tracking node started: rate={self.rate:.1f} Hz, '
            f'marker_timeout={self.marker_timeout:.2f} s')

    def state_callback(self, msg):
        if not (math.isfinite(msg.qpos1) and math.isfinite(msg.qpos2)):
            return
        self.q = (msg.qpos1, msg.qpos2)
        if self.target is None:
            # 첫 상태를 받으면 현재 자세를 목표로 삼아 로봇이 튀지 않게 한다.
            self.target = self.q
            self.get_logger().info(
                f'First robot state received: q1={msg.qpos1:.3f}, q2={msg.qpos2:.3f}')

    def marker_callback(self, msg):
        self.marker = msg
        # PC 사이의 시계가 맞지 않아도 되도록 받은 시각을 기준으로 삼는다.
        self.marker_time = time.monotonic()

    def marker_usable(self):
        """마커 관측값이 최근 것이고, 마커를 찾은 상태인지 확인한다."""
        if self.marker is None or not self.marker.detected:
            return False
        if time.monotonic() - self.marker_time > self.marker_timeout:
            return False
        position = self.marker.pose.position
        return math.isfinite(position.x) and math.isfinite(position.z) and position.z > 0.0

    def control_step(self):
        if self.q is None:
            return  # 로봇 상태를 받기 전에는 명령을 보내지 않는다.

        usable = self.marker_usable()
        if usable != self.tracking:
            self.tracking = usable
            self.get_logger().info(
                'Marker visible: tracking' if usable else 'Marker not available: holding pose')

        if usable:
            position = self.marker.pose.position
            self.target = compute_joint_target(
                self.target[0], self.q[1], position.x, position.z,
                gain=self.gain, max_step=self.max_step)
        # 마커를 쓸 수 없으면 마지막 목표를 그대로 다시 보내서 자세를 유지한다.

        cmd = CMD()
        cmd.xdes = 0.0
        cmd.ydes = 0.0
        cmd.q1des = float(self.target[0])
        cmd.q2des = float(self.target[1])
        self.cmd_pub.publish(cmd)


def main(args=None):
    rclpy.init(args=args)
    node = TrackingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
