#!/usr/bin/env python3
"""카메라와 인식 노드를 대신하는 시뮬레이션 마커 노드.

구독: robot_state (XYpos)
발행: /aruco/marker (MarkerObservation)
호출: /aruco_visualization/set_entity_state (Gazebo의 마커 판을 마커의 실제 위치로 옮긴다)

조작 창(로봇을 위에서 내려다본 그림)에서 마커를 움직인다.
- 마우스 왼쪽 버튼으로 누르거나 끌면 마커가 그 위치로 옮겨진다.
- q 키는 마커를 반시계 방향으로, e 키는 시계 방향으로 제자리에서 회전시킨다.

base 좌표계에 놓인 마커를 지금 카메라 위치에서 보면 어떻게 보일지 계산해서 발행한다.
마커가 화각을 벗어나거나 너무 비스듬하게 보이면 detected=false로 발행한다.
"""
import math
import random
import time

import cv2
import numpy as np
import rclpy
from gazebo_msgs.srv import SetEntityState
from rclpy.node import Node
from twolink_kinematics.arm_model import (
    ArmGeometry, aim_geometry, base_to_camera, camera_pose, camera_to_base, wrap_angle)
from twolink_msgs.msg import MarkerObservation, XYpos

WINDOW = 'marker control'
WINDOW_SIZE = 640                    # 조작 창의 한 변 [px]
LINK2_BODY_LENGTH = 0.126   # 관절 2에서 링크 2 몸체 끝까지의 길이 (link2.STL 기준) [m]
PIXELS_PER_METER = 500.0
ROTATE_STEP = math.radians(3.0)      # 키를 한 번 누를 때 마커가 도는 각도 [rad]
START_DISTANCE = 0.30                # 처음에 마커를 놓는 정렬 기준점 정면 거리 [m]
MARKER_HEIGHT = 0.20                 # base_link 기준 마커 높이 [m]. 카메라 높이와 같게 둔다.
MARKER_WIDTH = 0.08                  # Gazebo 마커 판의 폭 [m]
MARKER_LENGTH = 0.06                 # 인식하는 마커 무늬의 한 변 [m]
HALF_FOV = math.radians(69.0) / 2.0  # 카메라 수평 화각의 절반 [rad]
MIN_RANGE, MAX_RANGE = 0.08, 1.5     # 마커를 인식할 수 있는 거리 범위 [m]
MAX_INCIDENCE = math.radians(70.0)   # 마커 면을 이보다 비스듬하게 보면 인식하지 못한다 [rad]
# 측정 잡음의 표준편차: 좌우 위치 [m], 거리 [m], 마커 기울기 [rad]
NOISE_X, NOISE_Z, NOISE_TILT = 0.001, 0.003, math.radians(1.5)


def observe_marker(q1, q2, marker, normal_angle, geometry):
    """base 좌표계의 마커를 카메라에서 본 결과를 계산한다.

    marker: 마커의 base 좌표 (x, y) [m]
    normal_angle: base x축에서 마커 법선(마커 앞면이 향하는 방향)까지의 각도 [rad]
    반환: (x_cam, z_cam, tilt, visible)
          tilt는 카메라 광축 기준 마커의 기울기 [rad]로, 광축과 마커 면이 수직이면 0이다.
    """
    x_cam, z_cam = base_to_camera(q1, q2, marker[0], marker[1], geometry)
    _, _, heading = camera_pose(q1, q2, geometry)
    tilt = wrap_angle(heading + math.pi - normal_angle)
    distance = math.hypot(x_cam, z_cam)
    bearing = math.atan2(x_cam, z_cam)           # 광축에서 마커까지의 각도
    incidence = wrap_angle(bearing - tilt)       # 시선과 마커 법선이 이루는 각도
    visible = (z_cam > 0.0 and MIN_RANGE <= distance <= MAX_RANGE
               and abs(bearing) + math.atan2(MARKER_LENGTH / 2.0, distance) < HALF_FOV
               and abs(incidence) < MAX_INCIDENCE)
    return x_cam, z_cam, tilt, visible


def to_pixel(x, y):
    """base 좌표 [m]를 조작 창의 픽셀 좌표로 바꾼다 (x는 오른쪽, y는 위쪽)."""
    return (int(round(WINDOW_SIZE / 2 + x * PIXELS_PER_METER)),
            int(round(WINDOW_SIZE / 2 - y * PIXELS_PER_METER)))


def to_base(u, v):
    """조작 창의 픽셀 좌표를 base 좌표 [m]로 바꾼다."""
    return ((u - WINDOW_SIZE / 2) / PIXELS_PER_METER, (WINDOW_SIZE / 2 - v) / PIXELS_PER_METER)


class SimMarker(Node):
    def __init__(self):
        super().__init__('sim_marker')
        # 측정 잡음의 배율. 0이면 잡음을 넣지 않는다.
        self.noise_scale = self.declare_parameter('noise_scale', 1.0).value
        self.robot_base = self.declare_parameter('robot_base', 'twolinkbotO::base_link').value
        self.geometry = ArmGeometry()
        self.aim = aim_geometry(self.geometry)   # 정렬 기준점(링크 2 끝점)에서 본 값을 계산할 때 쓴다.

        self.q = None              # 로봇이 보고한 관절각
        self.marker = None         # 마커의 base 좌표 (x, y)
        self.normal_angle = 0.0    # 마커 법선의 방향 [rad]
        self.dragging = False      # 조작 창에서 마우스 왼쪽 버튼을 누르고 있는지 여부
        self.pending = None        # 응답을 기다리는 Gazebo 요청
        self.plate_retry_time = 0.0   # 이 시각 전에는 Gazebo 요청을 보내지 않는다.

        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.marker_pub = self.create_publisher(MarkerObservation, '/aruco/marker', 10)
        self.plate_client = self.create_client(
            SetEntityState, '/aruco_visualization/set_entity_state')
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.create_timer(1.0 / 30.0, self.update)
        self.get_logger().info(
            'Simulated marker started: drag in the "marker control" window to move the marker, '
            'press q / e in that window to rotate it')

    def state_callback(self, msg):
        self.q = (msg.qpos1, msg.qpos2)
        if self.marker is None:
            # 처음에는 정렬 기준점 정면에 카메라를 마주 보게 놓는다.
            self.marker = camera_to_base(self.q[0], self.q[1], 0.0, START_DISTANCE, self.aim)
            _, _, heading = camera_pose(self.q[0], self.q[1], self.geometry)
            self.normal_angle = wrap_angle(heading + math.pi)

    def on_mouse(self, event, u, v, _flags, _param):
        # 끄는 동안의 버튼 상태를 flags로 알려 주지 않는 환경이 있어서 직접 기억한다.
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging = False
        if self.dragging and event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_MOUSEMOVE):
            self.marker = to_base(u, v)

    def update(self):
        observation = None
        if self.q is not None and self.marker is not None:
            observation = observe_marker(
                self.q[0], self.q[1], self.marker, self.normal_angle, self.geometry)
            self.publish_observation(observation)
            self.move_plate()
        cv2.imshow(WINDOW, self.draw(observation))
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            self.normal_angle = wrap_angle(self.normal_angle + ROTATE_STEP)
        elif key == ord('e'):
            self.normal_angle = wrap_angle(self.normal_angle - ROTATE_STEP)

    def publish_observation(self, observation):
        x_cam, z_cam, tilt, visible = observation
        msg = MarkerObservation()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'camera_color_optical_frame'
        msg.detected = visible
        msg.id = 0 if visible else -1
        if visible:
            tilt += random.gauss(0.0, NOISE_TILT * self.noise_scale)
            msg.pose.position.x = x_cam + random.gauss(0.0, NOISE_X * self.noise_scale)
            msg.pose.position.z = z_cam + random.gauss(0.0, NOISE_Z * self.noise_scale)
            # 정면으로 보이는 자세(x축으로 180도 회전)를 카메라 y축으로 tilt만큼 돌린 자세
            msg.pose.orientation.x = math.cos(tilt / 2.0)
            msg.pose.orientation.y = 0.0
            msg.pose.orientation.z = -math.sin(tilt / 2.0)
            msg.pose.orientation.w = 0.0
        self.marker_pub.publish(msg)

    def move_plate(self):
        """Gazebo의 마커 판을 마커의 실제 위치로 옮긴다. Gazebo가 없으면 아무 일도 하지 않는다."""
        if (self.pending is not None or time.monotonic() < self.plate_retry_time
                or not self.plate_client.service_is_ready()):
            return
        request = SetEntityState.Request()
        state = request.state
        state.name = 'detected_aruco'
        state.reference_frame = self.robot_base
        state.pose.position.x, state.pose.position.y = self.marker
        state.pose.position.z = MARKER_HEIGHT
        # 판의 법선(+x)이 마커 법선 방향을 향하게 한다.
        state.pose.orientation.z = math.sin(self.normal_angle / 2.0)
        state.pose.orientation.w = math.cos(self.normal_angle / 2.0)
        self.pending = self.plate_client.call_async(request)
        self.pending.add_done_callback(self.on_plate_moved)

    def on_plate_moved(self, future):
        self.pending = None
        if not future.result().success:
            # 로봇이 아직 Gazebo에 없으면 실패한다. 오류 로그가 쌓이지 않게 잠시 뒤에 다시 시도한다.
            self.plate_retry_time = time.monotonic() + 1.0

    def draw(self, observation):
        """조작 창에 표시할 그림을 만든다."""
        image = np.full((WINDOW_SIZE, WINDOW_SIZE, 3), 255, dtype=np.uint8)
        center = to_pixel(0.0, 0.0)
        # 0.1 m 간격의 격자와 좌표축
        for i in range(-6, 7):
            offset = int(round(WINDOW_SIZE / 2 + i * 0.1 * PIXELS_PER_METER))
            color = (170, 170, 170) if i == 0 else (235, 235, 235)
            cv2.line(image, (offset, 0), (offset, WINDOW_SIZE), color, 1)
            cv2.line(image, (0, offset), (WINDOW_SIZE, offset), color, 1)
        cv2.putText(image, 'x', (WINDOW_SIZE - 20, center[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        cv2.putText(image, 'y', (center[0] + 8, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)
        # 카메라가 닿을 수 있는 가장 먼 거리
        reach = self.geometry.link1_length + math.hypot(
            self.geometry.camera_x, self.geometry.camera_y)
        cv2.circle(image, center, int(round(reach * PIXELS_PER_METER)), (200, 200, 200), 1)

        lines = ['drag: move marker    q / e: rotate marker']
        if self.q is None:
            lines.append('waiting for robot_state')
        else:
            q1, q2 = self.q
            elbow = (self.geometry.link1_length * math.cos(q1),
                     self.geometry.link1_length * math.sin(q1))
            cam_x, cam_y, heading = camera_pose(q1, q2, self.geometry)
            # 링크 2의 몸체는 관절 2에서 링크 축을 따라 뻗고, 카메라는 그 축에서 옆으로 떨어져 달려 있다.
            axis = (math.cos(q1 + q2), math.sin(q1 + q2))
            tip = (elbow[0] + LINK2_BODY_LENGTH * axis[0], elbow[1] + LINK2_BODY_LENGTH * axis[1])
            mount = (elbow[0] + self.geometry.camera_x * axis[0],
                     elbow[1] + self.geometry.camera_x * axis[1])
            # 정렬 기준선 (링크 2 끝점에서 광축 방향으로 뻗은 선)
            aim_x, aim_y, _ = camera_pose(q1, q2, self.aim)
            cv2.line(image, to_pixel(aim_x, aim_y),
                     to_pixel(aim_x + 0.6 * math.cos(heading), aim_y + 0.6 * math.sin(heading)),
                     (150, 200, 150), 1)
            # 카메라 화각
            for edge in (heading - HALF_FOV, heading + HALF_FOV):
                cv2.line(image, to_pixel(cam_x, cam_y),
                         to_pixel(cam_x + 0.6 * math.cos(edge), cam_y + 0.6 * math.sin(edge)),
                         (230, 180, 120), 1)
            # 로봇 팔과 카메라
            cv2.line(image, center, to_pixel(*elbow), (60, 60, 60), 5)
            cv2.line(image, to_pixel(*elbow), to_pixel(*tip), (110, 110, 110), 5)
            cv2.line(image, to_pixel(*mount), to_pixel(cam_x, cam_y), (110, 110, 110), 2)
            cv2.circle(image, center, 6, (0, 0, 0), -1)
            cv2.circle(image, to_pixel(cam_x, cam_y), 6, (200, 120, 0), -1)

        if self.marker is not None:
            visible = observation is not None and observation[3]
            color = (0, 160, 0) if visible else (0, 0, 220)
            x, y = self.marker
            side = (-math.sin(self.normal_angle) * MARKER_WIDTH / 2.0,
                    math.cos(self.normal_angle) * MARKER_WIDTH / 2.0)
            cv2.line(image, to_pixel(x - side[0], y - side[1]),
                     to_pixel(x + side[0], y + side[1]), color, 4)
            cv2.arrowedLine(image, to_pixel(x, y),
                            to_pixel(x + 0.06 * math.cos(self.normal_angle),
                                     y + 0.06 * math.sin(self.normal_angle)),
                            color, 2, tipLength=0.3)
        if observation is not None:
            _, _, tilt, visible = observation
            # 거리와 좌우 정렬은 추종 로직과 같이 정렬 기준점에서 잰 값을 보여 준다.
            x_aim, z_aim = base_to_camera(
                self.q[0], self.q[1], self.marker[0], self.marker[1], self.aim)
            lines.append('marker: detected' if visible else 'marker: NOT detected')
            lines.append(f'from link end: distance {math.hypot(x_aim, z_aim):.2f} m    '
                         f'center {math.degrees(math.atan2(x_aim, z_aim)):+.0f} deg    '
                         f'facing {math.degrees(tilt):+.0f} deg')
        for i, line in enumerate(lines):
            cv2.putText(image, line, (10, WINDOW_SIZE - 50 + 20 * i),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
        return image


def main(args=None):
    rclpy.init(args=args)
    node = SimMarker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
