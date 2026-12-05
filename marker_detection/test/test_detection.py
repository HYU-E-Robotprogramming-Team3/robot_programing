"""합성한 마커 영상으로 인식 노드의 자세 추정과 발행 내용을 검증."""
import math

import cv2
import numpy as np
import pytest
import rclpy
from cv_bridge import CvBridge
from marker_detection.aruco_detection_realsense import ArucoDetectorNode_Realsense
from sensor_msgs.msg import CameraInfo

WIDTH, HEIGHT = 640, 480
CAMERA_MATRIX = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
MARKER_LENGTH = 0.06


def render_marker(marker_id, position, tilt):
    """카메라 좌표계의 position에 놓이고 세로축으로 tilt만큼 돌아간 마커를 그린 영상을 만든다."""
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    size, margin = 200, 50
    if hasattr(cv2.aruco, 'drawMarker'):
        bits = cv2.aruco.drawMarker(dictionary, marker_id, size)
    else:
        bits = cv2.aruco.generateImageMarker(dictionary, marker_id, size)
    source = np.full((size + 2 * margin, size + 2 * margin), 255, np.uint8)
    source[margin:margin + size, margin:margin + size] = bits

    # 카메라를 정면으로 보는 자세에서 세로축으로 tilt만큼 돌린 마커의 회전 행렬
    alpha = math.pi + tilt
    rotation = np.array([[-math.cos(alpha), 0.0, -math.sin(alpha)],
                         [0.0, -1.0, 0.0],
                         [-math.sin(alpha), 0.0, math.cos(alpha)]])
    half = MARKER_LENGTH / 2
    corners = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]])
    image_points, _ = cv2.projectPoints(
        corners, cv2.Rodrigues(rotation)[0], np.array(position, dtype=float),
        CAMERA_MATRIX, np.zeros(5))
    source_points = np.float32([[margin, margin], [margin + size, margin],
                                [margin + size, margin + size], [margin, margin + size]])
    homography = cv2.getPerspectiveTransform(source_points, np.float32(image_points.reshape(4, 2)))
    gray = cv2.warpPerspective(source, homography, (WIDTH, HEIGHT), borderValue=160)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def node():
    rclpy.init()
    detector = ArucoDetectorNode_Realsense()
    detector.published = []
    detector.marker_pub.publish = detector.published.append
    info = CameraInfo()
    info.k = CAMERA_MATRIX.flatten().tolist()
    info.d = [0.0] * 5
    detector.camera_info_callback(info)
    yield detector
    detector.destroy_node()
    rclpy.shutdown()


def to_message(frame):
    message = CvBridge().cv2_to_imgmsg(frame, encoding='bgr8')
    message.header.frame_id = 'camera_color_optical_frame'
    message.header.stamp.sec = 12
    return message


def test_detected_marker_pose(node):
    position, tilt = (0.03, -0.01, 0.30), math.radians(20.0)
    node.image_callback(to_message(render_marker(7, position, tilt)))

    result = node.published[-1]
    assert result.detected
    assert result.id == 7
    assert result.header.frame_id == 'camera_color_optical_frame'
    assert result.header.stamp.sec == 12
    measured = result.pose.position
    assert (measured.x, measured.y, measured.z) == pytest.approx(position, abs=0.003)
    # 마커 법선(마커 z축)의 카메라 좌표계 방향
    q = result.pose.orientation
    normal_x = 2.0 * (q.x * q.z + q.w * q.y)
    normal_z = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    assert math.atan2(-normal_x, -normal_z) == pytest.approx(-tilt, abs=math.radians(3.0))


def test_no_marker_publishes_not_detected(node):
    blank = np.full((HEIGHT, WIDTH, 3), 160, np.uint8)
    node.image_callback(to_message(blank))

    result = node.published[-1]
    assert not result.detected
    assert result.id == -1


def test_target_id_filters_other_markers(node):
    node.target_id = 3
    node.image_callback(to_message(render_marker(7, (0.0, 0.0, 0.30), 0.0)))
    assert not node.published[-1].detected
    node.image_callback(to_message(render_marker(3, (0.0, 0.0, 0.30), 0.0)))
    assert node.published[-1].detected
