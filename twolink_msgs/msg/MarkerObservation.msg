# 인식 노드가 영상 한 프레임에서 얻은 마커 관측 결과
# 마커를 찾지 못한 프레임에도 detected=false 로 발행한다.

# stamp: 영상을 찍은 시각, frame_id: 카메라 좌표계 이름 (영상 메시지의 값을 그대로 복사)
std_msgs/Header header

# 마커를 찾았는지 여부
bool detected

# 마커 번호 (detected=false 이면 -1)
int32 id

# 카메라 좌표계 기준 마커 자세, 위치 단위 [m] (detected=false 이면 무시)
geometry_msgs/Pose pose
