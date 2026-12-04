import math
import yaml
from pathlib import Path

class GraspCalibration:
    """Single source of grasp geometry and empirical corrections (YAML only).

    Translation-only residual is not a substitute for a valid Hand-Eye/TCP.
    The detected 3D point is the *top visible surface*, not the cube center.
    """
    PATH = Path.home() / 'ur3e_ws/src/ur3e_ethernet_control/config/grasp_calibration.yaml'

    @classmethod
    def load(cls):
        data = yaml.safe_load(cls.PATH.read_text(encoding='utf-8'))
        if not isinstance(data, dict) or not isinstance(data.get('grasp_calibration'), dict):
            raise ValueError(f'Invalid YAML grasp_calibration mapping: {cls.PATH}')
        return cls(data['grasp_calibration'])

    def __init__(self, d):
        self.data = dict(d)
        self.vertical_mm = self.number('vertical_residual_mm', -50, 50)
        self.horizontal_mm = self.number('horizontal_residual_mm', 0, 50)
        self.base_y_offset_mm = self.number('base_y_offset_mm', -50, 50)
        self.yaw_offset_deg = self.number('yaw_offset_deg', -180, 180)
        self.depth_yaw_offsets = []
        for i in range(1, 5):
            key = f'depth_yaw_c{i}_deg'
            self.data.setdefault(key, self.yaw_offset_deg)
            self.depth_yaw_offsets.append(
                self.number(key, -180, 180)
            )

        self.prea_mm = self.number('pre_grasp_height_mm', 5, 100)
        # Depth-only trial corrections; do not change legacy calibration.
        self.data.setdefault('depth_camera_offset_mm', 2.5)
        self.data.setdefault('depth_descent_mm', 20.0)
        self.depth_camera_mm = self.number('depth_camera_offset_mm', 0, 10)
        self.data.setdefault('depth_lateral_offset_mm', 0.0)
        self.depth_lateral_mm = self.number('depth_lateral_offset_mm', -20, 20)
        self.depth_descent_mm = self.number('depth_descent_mm', 5, 30)
        self.data.setdefault('depth_base_x_offset_mm', 0.0)
        self.data.setdefault('depth_base_y_offset_mm', 0.0)
        self.depth_base_x_mm = self.number('depth_base_x_offset_mm', -50, 50)
        self.depth_base_y_mm = self.number('depth_base_y_offset_mm', -50, 50)

        if d.get('horizontal_direction') != 'image_left':
            raise ValueError('horizontal_direction must be image_left')
        self.height_mm = self.number('object_height_mm', 1, 200, optional=True)
        self.tcp_offset_mm = self.number('tcp_center_offset_z_mm', -300, 300, optional=True)
        self.table_mm = self.number('table_top_z_mm', -500, 500, optional=True)
        self.finger_below_mm = self.number('lowest_finger_below_tcp_mm', -300, 300, optional=True)
        self.min_finger_clearance_mm = self.number('minimum_finger_table_clearance_mm', 0, 50)
        self.min_tcp_z_mm = self.number('min_tcp_z_mm', -500, 500)
        self.verified = d.get('calibration_verified') is True
        self.auto = d.get('automatic_descent_enabled') is True

    def number(self, key, lo, hi, optional=False):
        v=self.data.get(key)
        if optional and v is None: return None
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not lo <= v <= hi:
            raise ValueError(f'grasp_calibration.{key} must be a number in [{lo},{hi}]'+(' or null' if optional else ''))
        return float(v)

    def describe(self):
        print('CALIBRATION YAML:', self.PATH)
        for k,v in self.data.items():print(f'  {k}: {v}')
        print('30mm/10mm are single-trial residuals, NOT proven global Hand-Eye error.')


def image_left_in_base(q):
    """Camera optical image-left (-X), rotated into base XY and normalized."""
    x,y,z,w=q.x,q.y,q.z,q.w
    norm=math.sqrt(x*x+y*y+z*z+w*w)
    if norm<.99 or norm>1.01:raise ValueError('Bad TF quaternion')
    # Column 0 of R(q), negated; image-left corresponds to optical -X.
    lx=-(1.-2.*(y*y+z*z))
    ly=-(2.*(x*y+z*w))
    n=math.hypot(lx,ly)
    if n < .2:raise ValueError('Camera image-left nearly vertical in base')
    return lx/n,ly/n


def rotate_pose_base_z(pose, angle_deg):
    """Rotate TCP orientation about base_link +Z (CCW from above)."""
    a = math.radians(angle_deg) / 2.0
    sn, cs = math.sin(a), math.cos(a)
    q = pose.pose.orientation
    x, y, z, w = q.x, q.y, q.z, q.w

    q.x = cs*x - sn*y
    q.y = sn*x + cs*y
    q.z = cs*z + sn*w
    q.w = cs*w - sn*z

    norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    if not math.isfinite(norm) or norm < 0.99 or norm > 1.01:
        raise RuntimeError("Invalid TCP orientation quaternion")
    q.x /= norm
    q.y /= norm
    q.z /= norm
    q.w /= norm

