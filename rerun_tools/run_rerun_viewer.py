#!/usr/bin/env python3
"""ROS 2 토픽을 Rerun 한 화면에 표시한다: 로봇과 마커(3D), 카메라 영상, 관절과 마커 그래프.

ROS 쪽은 Gazebo를 쓸 때와 같은 launch를 그대로 실행하면 된다.

구독: joint_states (sensor_msgs/JointState)
      robot_state (twolink_msgs/XYpos), des_value (twolink_msgs/CMD)
      /aruco/marker (twolink_msgs/MarkerObservation)
      /marker_display/markers (visualization_msgs/MarkerArray)
      /aruco/image (sensor_msgs/Image, 실제 카메라를 쓸 때만 발행된다)

로봇 모델은 twolink_gazebo의 xacro를 직접 변환해서 쓴다. Rerun이 D435 메시(d435.dae)를 읽지 못하므로
메시 경로를 주지 않고 변환해서, 카메라를 같은 크기의 상자로 그린다.
numpy 2를 쓰는 가상 환경에서 실행하므로 cv2와 cv_bridge는 불러오지 않는다.

실행 예:
    # 1) ROS 2 Humble 셸 (저장소 루트, 빌드한 뒤)
    source install/setup.bash
    ros2 launch twolink_gazebo sim.launch.py

    # 2) rerun_ros 가상 환경 (저장소 루트). sim.launch.py는 ROS_DOMAIN_ID를 99로 바꾸므로 같은 값을 준다.
    #    실제 로봇(all.launch.py)을 쓸 때는 ROS_DOMAIN_ID=99 를 붙이지 않는다.
    source install/setup.bash
    ROS_DOMAIN_ID=99 python rerun_tools/run_rerun_viewer.py
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import rclpy
import rerun as rr
import rerun.blueprint as rrb
import xacro
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from twolink_msgs.msg import CMD, MarkerObservation, XYpos
from visualization_msgs.msg import Marker, MarkerArray

JPEG_QUALITY = 80   # 영상을 이 품질의 JPEG로 압축해서 기록한다.


def to_xyz(point):
    return [point.x, point.y, point.z]


def marker_to_rerun(marker):
    """marker_display.py가 쓰는 네 가지 표시(공, 상자, 선, 화살표)를 Rerun 도형으로 바꾼다."""
    color = [int(255 * c) for c in (marker.color.r, marker.color.g, marker.color.b)]
    if marker.type == Marker.SPHERE:
        return rr.Points3D([to_xyz(marker.pose.position)], radii=marker.scale.x / 2, colors=color)
    if marker.type == Marker.CUBE:
        return rr.Boxes3D(centers=[to_xyz(marker.pose.position)], sizes=[to_xyz(marker.scale)],
                          colors=color, fill_mode='solid')
    points = [to_xyz(p) for p in marker.points]
    if marker.type == Marker.LINE_STRIP:
        return rr.LineStrips3D([points], radii=marker.scale.x / 2, colors=color)
    if marker.type == Marker.ARROW and len(points) == 2:
        return rr.Arrows3D(origins=[points[0]], vectors=[np.subtract(points[1], points[0])],
                           radii=marker.scale.x / 2, colors=color)
    return None


def load_robot():
    """로봇 모델을 Rerun에 올리고 화면 배치를 보낸다. 관절 변환을 계산할 때 쓸 모델을 반환한다."""
    xacro_path = Path(get_package_share_directory('twolink_gazebo')) / 'urdf' / 'twolinkbot.urdf.xacro'
    # Rerun의 URDF 로더는 파일 경로를 받으므로 임시 파일에 써서 넘긴다.
    with tempfile.TemporaryDirectory() as folder:
        urdf_path = Path(folder) / 'robot.urdf'
        urdf_path.write_text(xacro.process_file(str(xacro_path)).toxml())
        urdf = rr.urdf.UrdfTree.from_file_path(urdf_path)
        urdf.log_urdf_to_recording()
    rr.send_blueprint(rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(name='Robot', origin='/', contents=[
                '+ /**', '- /camera/**', f'- /{urdf.name}/collision_geometries/**']),
            rrb.Vertical(
                rrb.Spatial2DView(name='Camera', origin='/camera/image'),
                rrb.TimeSeriesView(name='Joint angle [rad]', origin='/joint_angle'),
                rrb.TimeSeriesView(name='Joint velocity [rad/s]', origin='/joint_velocity'),
                rrb.TimeSeriesView(name='Marker in camera frame [m]', origin='/marker'),
            ),
        ),
        collapse_panels=True,
    ))
    return urdf


class RerunViewer(Node):
    def __init__(self):
        super().__init__('rerun_viewer')
        self.urdf = load_robot()
        self.shown_markers = set()   # 지금 화면에 표시 중인 마커의 경로
        self.warned_encoding = False

        self.create_subscription(JointState, 'joint_states', self.joint_callback, 10)
        self.create_subscription(XYpos, 'robot_state', self.state_callback, 10)
        self.create_subscription(CMD, 'des_value', self.command_callback, 10)
        self.create_subscription(MarkerObservation, '/aruco/marker', self.observation_callback, 10)
        self.create_subscription(MarkerArray, '/marker_display/markers', self.markers_callback, 10)
        self.create_subscription(Image, '/aruco/image', self.image_callback, 10)
        self.get_logger().info(f'Rerun viewer started with the robot model "{self.urdf.name}"')

    def joint_callback(self, msg):
        for name, position in zip(msg.name, msg.position):
            joint = self.urdf.get_joint_by_name(name)
            if joint is not None:
                rr.log('transforms', joint.compute_transform(position))

    def state_callback(self, msg):
        rr.log('joint_angle/q1/actual', rr.Scalars(msg.qpos1))
        rr.log('joint_angle/q2/actual', rr.Scalars(msg.qpos2))
        rr.log('joint_velocity/q1', rr.Scalars(msg.qvel1))
        rr.log('joint_velocity/q2', rr.Scalars(msg.qvel2))

    def command_callback(self, msg):
        rr.log('joint_angle/q1/target', rr.Scalars(msg.q1des))
        rr.log('joint_angle/q2/target', rr.Scalars(msg.q2des))

    def observation_callback(self, msg):
        rr.log('marker/detected', rr.Scalars(float(msg.detected)))
        if msg.detected:
            # 카메라 좌표계에서 z는 거리, x는 좌우 치우침이다.
            rr.log('marker/distance', rr.Scalars(msg.pose.position.z))
            rr.log('marker/lateral', rr.Scalars(msg.pose.position.x))

    def markers_callback(self, msg):
        shown = set()
        for marker in msg.markers:
            shape = marker_to_rerun(marker)
            if shape is None:
                continue
            path = f'markers/{marker.id}'
            rr.log(path, shape, rr.CoordinateFrame(marker.header.frame_id))
            shown.add(path)
        # 이번 메시지에 없는 표시(마커를 놓쳤을 때의 상자, 선, 화살표)는 화면에서 지운다.
        for path in self.shown_markers - shown:
            rr.log(path, rr.Clear(recursive=False))
        self.shown_markers = shown

    def image_callback(self, msg):
        if msg.encoding not in ('rgb8', 'bgr8'):
            if not self.warned_encoding:
                self.warned_encoding = True
                self.get_logger().warn(f'Skipping /aruco/image: unsupported encoding "{msg.encoding}"')
            return
        # 한 줄의 바이트 수(step)가 width * 3 보다 클 수 있으므로 줄 단위로 자른다.
        rows = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        image = rr.Image(rows.reshape(msg.height, msg.width, 3), color_model=msg.encoding[:3].upper())
        rr.log('camera/image', image.compress(jpeg_quality=JPEG_QUALITY))


def main():
    parser = argparse.ArgumentParser(description='Show the robot, the marker and the tracking plots in Rerun.')
    parser.add_argument('--save', type=Path, help='record to this .rrd file instead of opening the viewer')
    args = parser.parse_args()

    rr.init('twolink_viewer', spawn=args.save is None)
    if args.save is not None:
        rr.save(args.save)
        print(f'Recording to {args.save} (open it later with: rerun {args.save})', flush=True)

    rclpy.init()
    node = RerunViewer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
