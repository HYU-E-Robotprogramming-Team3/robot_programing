#!/usr/bin/env python3
"""로봇과 serial_node를 대신하는 가짜 로봇 노드.

구독: des_value (CMD)
발행: robot_state (XYpos)

실제 로봇처럼 10 Hz로 상태를 보내고, 관절이 정해진 최대 속도로 목표를 따라간다.
serial_node와 같은 토픽을 쓰므로 두 노드를 동시에 실행하면 안 된다.
"""
import math

import rclpy
from rclpy.node import Node
from twolink_msgs.msg import CMD, XYpos


def step_toward(current, target, max_delta):
    """current를 target 쪽으로 max_delta 이내에서 옮긴다."""
    delta = max(-max_delta, min(max_delta, target - current))
    return current + delta


class FakeRobot(Node):
    def __init__(self):
        super().__init__('fake_robot')
        self.rate = self.declare_parameter('rate', 10.0).value            # 상태 발행 주기 [Hz]
        self.max_speed = self.declare_parameter('max_speed', 1.5).value   # 관절 최대 속도 [rad/s]
        self.q = [self.declare_parameter('q1_init', 0.0).value,
                  self.declare_parameter('q2_init', 0.0).value]
        self.target = list(self.q)

        self.create_subscription(CMD, 'des_value', self.command_callback, 10)
        self.state_pub = self.create_publisher(XYpos, 'robot_state', 10)
        self.create_timer(1.0 / self.rate, self.update)
        self.get_logger().info(
            f'Fake robot started: rate={self.rate:.1f} Hz, max_speed={self.max_speed:.2f} rad/s')

    def command_callback(self, msg):
        if not (math.isfinite(msg.q1des) and math.isfinite(msg.q2des)):
            self.get_logger().warning('Ignoring non-finite des_value command')
            return
        self.target = [msg.q1des, msg.q2des]

    def update(self):
        dt = 1.0 / self.rate
        previous = list(self.q)
        self.q = [step_toward(q, target, self.max_speed * dt)
                  for q, target in zip(self.q, self.target)]

        msg = XYpos()
        msg.qpos1 = float(self.q[0])
        msg.qpos2 = float(self.q[1])
        msg.qvel1 = float((self.q[0] - previous[0]) / dt)
        msg.qvel2 = float((self.q[1] - previous[1]) / dt)
        self.state_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FakeRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
