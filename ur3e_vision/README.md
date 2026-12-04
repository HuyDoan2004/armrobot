# UR3e Vision (chỉ nhận diện, chưa camera–robot calibration)

Package **mới**, tách biệt hoàn toàn với `~/Documents/AI_jetson` (robot 5DOF). Không điều khiển UR3 và không publish trong frame `base_link`.

## Công nghệ gốc

Node kế thừa trực tiếp thuật toán từ `nanoowl_nanosam_rgbd_ros_publisher.py` (file người dùng cung cấp): NanoOWL text detection → chọn bbox có confidence cao nhất → NanoSAM mask → largest component → mask erode → depth gate → median 3D point cloud. Dùng RGB/Depth/CameraInfo của driver ROS RealSense, **không mở camera trực tiếp**.

## 1. Cài đặt vào workspace

```bash
cd ~/ur3e_ws/src
# Giải nén zip: ur3e_vision nằm trực tiếp trong src
cd ~/ur3e_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select ur3e_vision
source install/setup.bash
```

**Môi trường Python**: cần `rclpy`, `cv_bridge`, `torch`, `PIL`, `cv2`, `nanoowl`, `nanosam` và các TensorRT engines như bên 5DOF. Việc có thư mục mã nguồn không đảm bảo package import được trong Python đang chạy `ros2`. Kiểm tra bằng:

```bash
python3 -c 'from nanoowl.owl_predictor import OwlPredictor; from nanosam.utils.predictor import Predictor; import rclpy, cv_bridge; print("imports OK")'
ls -lh ~/Documents/AI_jetson/nanoowl/data/*.engine ~/Documents/AI_jetson/nanosam/data/*.engine
```

Nếu module không import được mà chỉ có mã nguồn, có thể bổ sung đường dẫn **trong terminal UR3 hiện tại** (không sửa dự án 5DOF):

```bash
export PYTHONPATH="$HOME/Documents/AI_jetson/nanoowl:$HOME/Documents/AI_jetson/nanosam:${PYTHONPATH}"
```

Lưu ý: NanoOWL/NanoSAM có thể cần thêm dependency đã cài trong môi trường 5DOF. Tránh cài lại TensorRT/PyTorch một cách tùy tiện trên Jetson.

## 2. RealSense (terminal 1)

Khởi động camera bằng launch đang hoạt động trong `~/ur3e_ws` của bạn. Bảo đảm ROS topic:

```bash
ros2 topic list | grep -E 'color/image_raw|aligned_depth_to_color/image_raw|color/camera_info'
ros2 topic hz /camera/camera/color/image_raw
ros2 topic echo /camera/camera/color/camera_info --once
```

Bắt buộc **depth đã align về color** cùng độ phân giải với RGB. Nếu tên topic khác, dùng ROS remap hoặc sửa hằng số topic trong `detector_node.py` (không sửa bên 5DOF).

## 3. Chạy detection (terminal 2)

```bash
cd ~/ur3e_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch ur3e_vision vision.launch.py
```

## 4. Gửi lệnh phát hiện (terminal 3)

```bash
source ~/ur3e_ws/install/setup.bash
ros2 topic pub --once /ur3e_vision/object_prompt std_msgs/msg/String "{data: 'bottle'}"
ros2 topic echo /ur3e_vision/detection std_msgs/msg/String
ros2 topic echo /ur3e_vision/object_point_camera geometry_msgs/msg/PointStamped
```

Trong terminal chạy `ros2 run ur3e_vision detector` trực tiếp, có thể nhập prompt bằng bàn phím (nếu terminal hỗ trợ TTY). Mỗi request snapshot frame mới nhất và không tự nhận diện liên tục. Nếu đang bận infer sẽ bỏ qua prompt mới.

## Output

- `/ur3e_vision/detection` (`std_msgs/String`) JSON: `valid`, `state`, `label`, `bbox`, `centroid_2d`, `camera_xyz_m`, `camera_frame`, `rgb_depth_dt_ms`, v.v.
- `/ur3e_vision/detection_mask` (`sensor_msgs/Image`, mono8)
- `/ur3e_vision/object_point_camera` (`geometry_msgs/PointStamped`), **chỉ có khi result valid**; frame từ CameraInfo (dự kiến `camera_color_optical_frame`).

**Ý nghĩa tọa độ:** X sang phải, Y xuống dưới, Z hướng về phía vật thể theo trục quang học; đơn vị mét. Đây là **tâm trung vị của các điểm depth trên bề mặt nhìn thấy**, không phải tâm khối 3D của vật thể. Không dùng trực tiếp làm mục tiêu gắp.

## Safety / giới hạn

- Không load `camera_extrinsic.yaml`, không TF sang `base_link`, chưa calibration.
- Không sửa MoveIt, `ur3e_pick_place.py` hay gửi lệnh robot.
- `PointStamped` không có trạng thái invalid: consumer sau này **phải** theo dõi `/ur3e_vision/detection` và kiểm tra timestamp/`valid`/`state` để tránh dùng điểm cũ.
- RGB và depth trong code gốc là latest-frame với ngưỡng timestamp, **không phải đồng bộ chính xác qua message_filters**. Nếu chuyển động nhanh cần cải thiện đồng bộ trước khi dùng cho gắp tự động.
- Nếu depth 16UC1 dùng scale cấu hình `depth_scale_m_per_unit`; kiểm tra tương ứng với camera.
- Các `.engine` hiện tham chiếu tới thư mục cũ **chỉ để đọc file model**, không sửa chương trình 5DOF.

## Debug RGB overlay (v0.1.1)

The detector publishes `/ur3e_vision/debug_image` (`sensor_msgs/msg/Image`, `bgr8`)
after each inference, including failed detections. The output is the RGB frame
captured for that request, with a NanoSAM green overlay, mask contours,
NanoOWL bounding box, centroid, label, score, and camera-frame XYZ when valid.
This is **not** a live video stream: send another prompt to get a fresh frame.
The computation, engine paths, detection JSON, and point topic remain unchanged.

View with `ros2 run rqt_image_view rqt_image_view` and choose
`/ur3e_vision/debug_image`; then send a prompt e.g. `a green cube`.
