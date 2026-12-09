"""twolink 로봇의 치수와 좌표 변환.

ROS에 의존하지 않는 순수 계산 모듈이라서 단위 테스트로 바로 검증할 수 있다.

좌표계 약속
- base 좌표계: joint1 회전축이 원점이고, 로봇이 움직이는 수평면이 x-y 평면이다.
- 카메라 좌표계: 광축(바라보는 방향)이 z, 영상의 오른쪽이 x, 영상의 아래쪽이 y이다.
- 로봇은 수평면에서만 움직이므로 이 모듈은 카메라 좌표계의 (x, z) 성분만 다룬다.
"""
import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class ArmGeometry:
    """로봇과 카메라의 치수.

    카메라 위치는 컬러 센서의 광학 중심이다. D435 몸체의 중앙을 link2 끝의 고정 구멍 3개가 이루는
    원의 중심(link2 좌표계 x 0.102, y 0)에 두고 광축을 link2의 x축으로 향하게 달았다고 보고 계산한
    값이다 (컬러 센서는 몸체 중앙에서 앞으로 0.008, 옆으로 0.0325 떨어져 있다). 자로 잰 값은 아니다.

    정렬 기준점은 마커와의 좌우 정렬과 거리를 재는 점이다. 렌즈가 link2의 축에서 옆으로 치우쳐
    있으므로, 렌즈 대신 link2 끝의 원 중심을 기준으로 삼아 link2의 축이 마커를 향하게 한다.
    """

    link1_length: float = 0.143  # joint1 축에서 joint2 축까지의 거리 [m]
    camera_x: float = 0.110      # link2 좌표계에서 본 카메라 위치 x [m]
    camera_y: float = 0.0325     # link2 좌표계에서 본 카메라 위치 y [m]
    camera_yaw: float = 0.0      # link2 x축에서 카메라 광축까지의 각도 [rad]
    aim_x: float = 0.102         # link2 좌표계에서 본 정렬 기준점 x [m]
    aim_y: float = 0.0           # link2 좌표계에서 본 정렬 기준점 y [m]


def aim_geometry(geometry):
    """카메라 위치 자리에 정렬 기준점을 넣은 치수.

    이 치수로 camera_pose, base_to_camera를 계산하면 렌즈가 아니라 정렬 기준점에서 본 값이 나온다.
    마커, 렌즈, 정렬 기준점이 이루는 삼각형에서 기준점과 마커를 잇는 변을 구하는 것과 같다.
    """
    return replace(geometry, camera_x=geometry.aim_x, camera_y=geometry.aim_y)


def wrap_angle(angle):
    """각도를 (-pi, pi] 범위로 접는다."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    return math.pi if wrapped == -math.pi else wrapped


def camera_pose(q1, q2, geometry):
    """관절각으로 base 좌표계의 카메라 위치와 광축 방향을 계산한다 (정기구학).

    반환: (x, y, heading). heading은 base x축에서 광축까지의 각도 [rad].
    """
    link2_angle = q1 + q2
    x = (geometry.link1_length * math.cos(q1)
         + geometry.camera_x * math.cos(link2_angle)
         - geometry.camera_y * math.sin(link2_angle))
    y = (geometry.link1_length * math.sin(q1)
         + geometry.camera_x * math.sin(link2_angle)
         + geometry.camera_y * math.cos(link2_angle))
    return x, y, wrap_angle(link2_angle + geometry.camera_yaw)


def camera_to_base(q1, q2, x_cam, z_cam, geometry):
    """카메라 좌표계의 수평면 점 (x_cam, z_cam)을 base 좌표계 (x, y)로 옮긴다."""
    cam_x, cam_y, heading = camera_pose(q1, q2, geometry)
    # 광축 방향은 (cos, sin), 영상 오른쪽 방향은 (sin, -cos)이다.
    x = cam_x + z_cam * math.cos(heading) + x_cam * math.sin(heading)
    y = cam_y + z_cam * math.sin(heading) - x_cam * math.cos(heading)
    return x, y


def base_to_camera(q1, q2, x, y, geometry):
    """base 좌표계의 점 (x, y)를 카메라 좌표계의 수평면 점 (x_cam, z_cam)으로 옮긴다."""
    cam_x, cam_y, heading = camera_pose(q1, q2, geometry)
    dx, dy = x - cam_x, y - cam_y
    x_cam = dx * math.sin(heading) - dy * math.cos(heading)
    z_cam = dx * math.cos(heading) + dy * math.sin(heading)
    return x_cam, z_cam


def marker_normal_in_camera(qx, qy, qz, qw):
    """마커 자세 쿼터니언에서 마커 법선(마커 z축)의 카메라 좌표계 (x, z) 성분을 구한다.

    카메라가 마커를 정면으로 바라보면 법선이 카메라를 향하므로 (0, -1)이 나온다.
    """
    normal_x = 2.0 * (qx * qz + qw * qy)
    normal_z = 1.0 - 2.0 * (qx * qx + qy * qy)
    return normal_x, normal_z
