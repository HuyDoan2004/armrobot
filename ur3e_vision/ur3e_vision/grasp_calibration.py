#!/usr/bin/env python3
"""Grasp geometry and calibration helpers for UR3e Vision.

This module is intentionally separate from detector_node.py so future
calibration/pose-estimation code does not inflate the inference node.

The current silhouette method returns diagnostic orientation ONLY.
It cannot infer a physically verified grasp pose from a 2D mask alone.
Preview publishes markers only; no robot commands or automatic corrections.
"""

import cv2
import numpy as np


def estimate_mask_orientation(mask, K, depth_m, xyz_camera):
    """Diagnostic silhouette axes, NOT a calibrated physical grasp pose.

    A 2-D mask cannot distinguish the visible top face from side faces,
    and a perspective projection cannot yield exact 3-D cuboid edges.
    Return image-space candidate axes for visual/kinematic validation.
    """
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return {"status": "no_contour", "usable_for_auto_grasp": False}
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 80:
        return {"status": "too_small", "usable_for_auto_grasp": False}
    rect = cv2.minAreaRect(cnt)
    verts = cv2.boxPoints(rect).astype(np.float64)
    axes = [verts[1] - verts[0], verts[2] - verts[1]]
    lengths = [float(np.linalg.norm(a)) for a in axes]
    if min(lengths) < 5.0:
        return {"status": "degenerate", "usable_for_auto_grasp": False}
    # 180-degree direction symmetry; choose principal rectangle axis.
    idx = int(np.argmax(lengths))
    axis_px = axes[idx] / lengths[idx]
    center_uv = np.array(rect[0], dtype=np.float64)
    z = float(xyz_camera[2])
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    def unproject(uv):
        return np.array([(uv[0] - cx)*z/fx, (uv[1] - cy)*z/fy, z],
                        dtype=np.float64)
    # 1 cm projected axis diagnostic. Assumes constant depth only
    # for plotting an approximate direction; NOT a measured 3D edge.
    half_pixels = 12.0
    start = unproject(center_uv - half_pixels * axis_px)
    end = unproject(center_uv + half_pixels * axis_px)
    approx_fill = area / max(1.0, float(rect[1][0] * rect[1][1]))
    return {
        "status": "silhouette_candidate_only",
        "usable_for_auto_grasp": False,
        "reason": "Visible object mask is not a calibrated 3D top face/edge; TCP and object geometry unverified",
        "rectangle_uv_px": [[float(v) for v in row] for row in verts],
        "axis_uv_unit": [float(v) for v in axis_px],
        "axis_camera_endpoints_m": [start.tolist(), end.tolist()],
        "rect_width_height_px": [float(rect[1][0]), float(rect[1][1])],
        "contour_fill_ratio": round(float(approx_fill), 4),
        "axis_ambiguity_deg": 180,
        "method": "minAreaRect on NanoSAM 2D silhouette; depth at median visible surface",
    }



def project_silhouette_axis_to_base(geometry, transform_point):
    """Annotate a *diagnostic* 2D silhouette axis using a timestamped TF callback.

    transform_point(camera_xyz) -> base_xyz, where caller supplies a transform
    evaluated at the exact RGB capture timestamp.
    Never marks the returned direction as safe for automatic grasping.
    """
    if not geometry or geometry.get("status") != "silhouette_candidate_only":
        return geometry
    a, b = geometry["axis_camera_endpoints_m"]
    a_b = np.asarray(transform_point(a), dtype=np.float64)
    b_b = np.asarray(transform_point(b), dtype=np.float64)
    d_xy = b_b[:2] - a_b[:2]
    if not np.all(np.isfinite(d_xy)) or np.linalg.norm(d_xy) <= 1e-6:
        geometry["base_axis_status"] = "projected_axis_degenerate"
    else:
        geometry["silhouette_axis_base_yaw_deg"] = float(
            np.degrees(np.arctan2(d_xy[1], d_xy[0])) % 180.0
        )
        geometry["base_axis_status"] = "projected_2d_only"
    geometry["usable_for_auto_grasp"] = False
    return geometry

# Standalone ROS 2 tool-axis and object-axis diagnostic monitor.
# The detection node and its published messages are not modified.

def quaternion_matrix_xyzw(q):
    """Convert geometry_msgs Quaternion to 3x3 rotation, without scipy."""
    x, y, z, w = (float(q.x), float(q.y), float(q.z), float(q.w))
    n = x*x + y*y + z*z + w*w
    if n < 1e-14:
        raise ValueError("Invalid zero quaternion")
    k = 2.0 / n
    return np.array([
        [1-k*(y*y+z*z), k*(x*y-z*w), k*(x*z+y*w)],
        [k*(x*y+z*w), 1-k*(x*x+z*z), k*(y*z-x*w)],
        [k*(x*z-y*w), k*(y*z+x*w), 1-k*(x*x+y*y)],
    ], dtype=np.float64)


def jaw_axis_tcp(axis, angle_deg):
    """Unit jaw closing-axis direction in TCP frame for a candidate Z rotation."""
    a = np.deg2rad(float(angle_deg))
    c, s = float(np.cos(a)), float(np.sin(a))
    if axis == "x":
        return np.array([c, s, 0.0])
    if axis == "y":
        return np.array([-s, c, 0.0])
    raise ValueError("jaw_axis_tcp must be 'x' or 'y'")


def axis_yaw_deg(v):
    return float(np.degrees(np.arctan2(v[1], v[0])) % 180.0)


def main(args=None):
    import json
    import rclpy
    from rclpy.node import Node
    from rclpy.time import Time
    from std_msgs.msg import String
    from geometry_msgs.msg import Point
    from visualization_msgs.msg import Marker, MarkerArray
    from tf2_ros import Buffer, TransformListener

    class GraspCalibrationMonitor(Node):
        def __init__(self):
            super().__init__('ur3e_grasp_calibration')
            self.declare_parameter('jaw_axis_tcp', 'x')
            self.declare_parameter('mount_offset_deg', -45.0)
            self.declare_parameter('axis_length_m', 0.10)
            self.axis = str(self.get_parameter('jaw_axis_tcp').value)
            self.angle_deg = float(self.get_parameter('mount_offset_deg').value)
            self.length = float(self.get_parameter('axis_length_m').value)
            jaw_axis_tcp(self.axis, self.angle_deg)
            if not np.isfinite(self.angle_deg) or not 0.01 <= self.length <= 0.5:
                raise ValueError('Invalid preview parameters')
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.marker_pub = self.create_publisher(MarkerArray, '/ur3e_grasp_calibration/markers', 10)
            self.geometry = None
            self.received_ns = 0
            self.capture_stamp = None
            self.create_subscription(String, '/ur3e_vision/detection', self.on_detection, 10)
            self.create_timer(0.5, self.publish_markers)
            self.get_logger().info('DEPTH 3D grasp preview READY; no motion commands')

        def on_detection(self, msg):
            self.geometry = None
            try:
                d = json.loads(msg.data)
                g = d.get('rgbd_geometry', {})
                if not d.get('recognition_valid', d.get('valid')) or d.get('base_frame') != 'base_link':
                    return
                if (g.get('base_tf_status') != 'ok' or g.get('geometry_quality') != 'candidate_good'
                        or not g.get('rectangle_found') or g.get('quality_flags')):
                    return
                p = np.asarray(g['cuboid_center_base_m'], dtype=float)
                a = np.asarray(g['jaw_closing_axis_base'], dtype=float)
                top = np.asarray(g['top_corners_base_m'], dtype=float)
                bottom = np.asarray(g['bottom_corners_base_m'], dtype=float)
                n = np.asarray(g['approach_axis_base'], dtype=float)
                if p.shape != (3,) or a.shape != (3,) or n.shape != (3,) or top.shape != (4,3) or bottom.shape != (4,3):
                    return
                if not all(np.isfinite(v).all() for v in (p,a,n,top,bottom)):
                    return
                if min(np.linalg.norm(a), np.linalg.norm(n)) < 1e-6:
                    return
                self.geometry = (p, a/np.linalg.norm(a), n/np.linalg.norm(n), top, bottom)
                self.received_ns = self.get_clock().now().nanoseconds
                self.capture_stamp = d.get("image_stamp_sec")
                self.get_logger().info('DEPTH center mm={} | jaw yaw={:.2f} deg | span={:.2f} mm | PREVIEW ONLY'.format(
                    np.round(p*1000, 3).tolist(), g['jaw_closing_yaw_base_deg'], g['jaw_span_mm']))
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                self.get_logger().warning('No valid 3D grasp geometry: {}'.format(exc))

        def marker(self, idx, ns, kind, rgb):
            m = Marker()
            m.header.frame_id = 'base_link'
            m.header.stamp = self.get_clock().now().to_msg()
            m.ns, m.id, m.type, m.action = ns, idx, kind, Marker.ADD
            m.pose.orientation.w = 1.0
            m.color.r, m.color.g, m.color.b = rgb
            m.color.a = 1.0
            m.lifetime.sec = 1
            return m

        @staticmethod
        def point(v):
            p = Point()
            p.x, p.y, p.z = map(float, v)
            return p

        def arrow(self, idx, ns, start, axis, rgb, length):
            m = self.marker(idx, ns, Marker.ARROW, rgb)
            m.points = [self.point(start), self.point(start + axis*length)]
            m.scale.x, m.scale.y, m.scale.z = 0.0015, 0.004, 0.006
            return m

        def publish_markers(self):
            out = MarkerArray()
            try:
                tf = self.tf_buffer.lookup_transform('base_link', 'grasp_tcp', Time())
                tr = tf.transform.translation
                p = np.array([tr.x,tr.y,tr.z])
                R = quaternion_matrix_xyzw(tf.transform.rotation)
                jaw = R @ jaw_axis_tcp(self.axis, self.angle_deg)
                out.markers.append(self.arrow(1,'tcp_jaw',p,jaw,(0.,0.9,0.9),self.length))
            except Exception:
                pass  # Geometry preview does not depend on live TCP availability.
            age = (self.get_clock().now().nanoseconds-self.received_ns)*1e-9
            if self.geometry is not None:
                p,a,n,top,bottom = self.geometry
                m = self.marker(2,'depth_cuboid_center',Marker.SPHERE,(1.,0.1,0.1))
                m.pose.position = self.point(p)
                m.scale.x = m.scale.y = m.scale.z = 0.004
                out.markers.append(m)
                m = self.marker(3,'depth_cuboid',Marker.LINE_LIST,(0.1,1.,0.2))
                m.scale.x = 0.001
                for i in range(4):
                    j = (i+1)%4
                    for u,v in ((top[i],top[j]),(bottom[i],bottom[j]),(top[i],bottom[i])):
                        m.points.extend([self.point(u),self.point(v)])
                out.markers.append(m)
                out.markers.append(self.arrow(4,'depth_jaw_positive',p,a,(1.,0.2,0.8),0.04))
                out.markers.append(self.arrow(5,'depth_jaw_negative',p,-a,(1.,0.2,0.8),0.04))
                out.markers.append(self.arrow(6,'depth_approach',p-n*0.06,n,(0.2,0.4,1.),0.06))
                m = self.marker(7,'depth_snapshot_label',Marker.TEXT_VIEW_FACING,(1.,1.,1.))
                m.pose.position = self.point(p + np.array([0.,0.,0.055]))
                m.scale.z = 0.008
                m.text = f"Depth snapshot | {max(0.,age):.1f}s | PREVIEW"
                out.markers.append(m)
            self.marker_pub.publish(out)

    rclpy.init(args=args)
    node = GraspCalibrationMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()


