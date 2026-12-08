#!/usr/bin/env python3
"""로봇과 serial_node를 대신하는 시뮬레이션 로봇 노드.

구독: des_value (CMD)
발행: robot_state (XYpos)

실제 로봇처럼 10 Hz로 상태를 보내고, 관절이 명령을 1차 지연으로 따라간다.
serial_node와 같은 토픽을 쓰므로 두 노드를 같은 도메인에서 동시에 실행하면 안 된다.
"""
import math

import rclpy
from rclpy.node import Node
from twolink_msgs.msg import CMD, XYpos

STEP = 0.01   # 관절각을 갱신하는 주기 [s]


class SimRobot(Node):
    def __init__(self):
        super().__init__('sim_robot')
        self.rate = self.declare_parameter('rate', 10.0).value   # 상태 발행 주기 [Hz]
        # 관절이 명령을 따라가는 시정수 [s]
        self.time_constant = self.declare_parameter('time_constant', 0.12).value
        self.q = [self.declare_parameter('q1_init', 0.0).value,
                  self.declare_parameter('q2_init', 1.57).value]
        self.qvel = [0.0, 0.0]
        self.target = list(self.q)

        self.create_subscription(CMD, 'des_value', self.command_callback, 10)
        self.state_pub = self.create_publisher(XYpos, 'robot_state', 10)
        self.create_timer(STEP, self.move_joints)
        self.create_timer(1.0 / self.rate, self.publish_state)
        self.get_logger().info(
            f'Simulated robot started: rate={self.rate:.1f} Hz, '
            f'time_constant={self.time_constant:.2f} s')

    def command_callback(self, msg):
        if not (math.isfinite(msg.q1des) and math.isfinite(msg.q2des)):
            self.get_logger().warning('Ignoring non-finite des_value command')
            return
        self.target = [msg.q1des, msg.q2des]

    def move_joints(self):
        blend = 1.0 - math.exp(-STEP / self.time_constant)
        for i in range(2):
            change = (self.target[i] - self.q[i]) * blend
            self.q[i] += change
            self.qvel[i] = change / STEP

    def publish_state(self):
        msg = XYpos()
        msg.qpos1 = float(self.q[0])
        msg.qpos2 = float(self.q[1])
        msg.qvel1 = float(self.qvel[0])
        msg.qvel2 = float(self.qvel[1])
        self.state_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = SimRobot()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
