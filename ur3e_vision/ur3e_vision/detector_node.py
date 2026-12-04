#!/usr/bin/env python3

import json
from array import array
import os
import threading
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from collections import deque

import cv2
import numpy as np
import PIL.Image
import torch

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from tf2_ros import Buffer, TransformListener, TransformException
from rclpy.qos import (qos_profile_sensor_data, QoSProfile,
                       ReliabilityPolicy, DurabilityPolicy)

from sensor_msgs.msg import Image, CameraInfo, PointCloud2, PointField
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String, Header
from cv_bridge import CvBridge

from nanoowl.owl_predictor import OwlPredictor
from nanosam.utils.predictor import Predictor as SamPredictor
from ur3e_vision.debug_overlay import render_live_overlay
from ur3e_vision.rgbd_geometry import (
    estimate_rgbd_geometry,
    transform_rgbd_geometry_to_base,
)
from ur3e_vision.grasp_calibration import (
    estimate_mask_orientation,
    project_silhouette_axis_to_base,
)


RGB_TOPIC = "/camera/camera/color/image_raw"
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"
CAMERA_INFO_TOPIC = "/camera/camera/color/camera_info"
PROMPT_TOPIC = "/ur3e_vision/object_prompt"
DETECTION_TOPIC = "/ur3e_vision/detection"
MASK_TOPIC = "/ur3e_vision/detection_mask"
POINT_TOPIC = "/ur3e_vision/object_point_camera"
BASE_POINT_TOPIC = "/ur3e_vision/object_point_base"
DEBUG_TOPIC = "/ur3e_vision/debug_image"


def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def largest_component(mask):
    mask_u8 = mask.astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8,
        connectivity=8,
    )

    if count <= 1:
        return mask

    idx = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    return labels == idx


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)

    if len(xs) == 0:
        raise RuntimeError("Empty NanoSAM mask")

    return float(xs.mean()), float(ys.mean())



class NanoOwlNanoSamRosPublisher(Node):
    """
    Integration step:

        ROS RGB
          -> NanoOWL
          -> best bbox
          -> NanoSAM
          -> binary object mask
          + aligned depth + color intrinsics
          -> object-only 3D points in camera optical frame
          -> /ai/detection      (JSON)
          -> /ai/detection_mask (mono8 Image)

    Applies calibrated TF for an additional base_link point output.
    No robot command.
    No extra OpenCV window.
    """

    def __init__(self):
        super().__init__("ur3e_vision_detector")

        self.bridge = CvBridge()

        # Historical TF lookup: the inference result refers to the RGB capture
        # time, not the time when NanoOWL/NanoSAM finishes. Never silently use
        # the latest robot pose as a substitute for a missing historical pose.
        self.tf_buffer = Buffer(cache_time=Duration(seconds=120.0))
        # Run TF subscriptions on a dedicated ROS node + executor thread.
        # Do not set spin_thread=True on *self*: rclpy.spin(self) already
        # owns the detector node and the two executors would conflict.
        # This keeps historical /tf updates flowing while the detector's
        # image callbacks, debug publisher and inference are busy.
        self.tf_node = Node("ur3e_vision_tf_listener")
        self.tf_listener = TransformListener(
            self.tf_buffer,
            self.tf_node,
            spin_thread=True,
        )

        self.frame_lock = threading.Lock()
        self.latest_bgr = None
        self.latest_header = None
        self.latest_rgb_stamp_ns = 0

        self.latest_depth_m = None
        self.latest_depth_header = None
        self.latest_depth_stamp_ns = 0
        # Keep a short history so a prompt can use the closest RGB/depth
        # timestamps, rather than pairing whichever callbacks ran last.
        self.rgb_history = deque(maxlen=12)
        self.depth_history = deque(maxlen=16)
        self.pending_prompt = None
        self.pending_prompt_deadline = 0.0

        self.camera_K = None
        self.camera_frame = "camera_color_optical_frame"

        self.frame_count = 0

        self.state_lock = threading.Lock()
        self.busy = False
        self.request_id = 0

        # Rendering state is separate from the inference result/state.
        self.overlay_lock = threading.Lock()
        self.display_result = None
        self.display_mask = None
        self.display_result_time = None
        self.display_status = "NO DETECTION YET"

        self.stop_event = threading.Event()
        self.inference_pool = ThreadPoolExecutor(max_workers=1)

        # ------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------
        default_owl_engine = os.path.expanduser(
            "~/Documents/AI_jetson/nanoowl/data/"
            "owl_image_encoder_patch32.engine"
        )

        default_sam_image_engine = os.path.expanduser(
            "~/Documents/AI_jetson/nanosam/data/"
            "resnet18_image_encoder.engine"
        )

        default_sam_mask_engine = os.path.expanduser(
            "~/Documents/AI_jetson/nanosam/data/"
            "mobile_sam_mask_decoder.engine"
        )

        self.declare_parameter("debug_fps", 10.0)
        self.declare_parameter("base_frame", "base_link")
        self.declare_parameter("threshold", 0.10)
        self.declare_parameter("min_depth_m", 0.10)
        self.declare_parameter("max_depth_m", 2.00)
        self.declare_parameter("depth_scale_m_per_unit", 0.001)
        self.declare_parameter("depth_gate_m", 0.03)
        self.declare_parameter("mask_erode_px", 3)
        self.declare_parameter("max_rgb_depth_dt_ms", 100.0)
        self.declare_parameter("pair_max_age_ms", 500.0)
        self.declare_parameter("pair_wait_sec", 2.0)
        self.declare_parameter("owl_engine", default_owl_engine)
        self.declare_parameter("sam_image_engine", default_sam_image_engine)
        self.declare_parameter("sam_mask_engine", default_sam_mask_engine)

        self.base_frame = str(self.get_parameter("base_frame").value)
        self.debug_fps = float(self.get_parameter("debug_fps").value)
        if not 0.1 <= self.debug_fps <= 30.0:
            raise ValueError("debug_fps must be between 0.1 and 30")

        self.threshold = float(
            self.get_parameter("threshold").value
        )
        self.min_depth_m = float(
            self.get_parameter("min_depth_m").value
        )
        self.max_depth_m = float(
            self.get_parameter("max_depth_m").value
        )
        self.depth_scale_m_per_unit = float(self.get_parameter("depth_scale_m_per_unit").value)
        self.depth_gate_m = float(
            self.get_parameter("depth_gate_m").value
        )
        self.mask_erode_px = int(
            self.get_parameter("mask_erode_px").value
        )
        self.max_rgb_depth_dt_ms = float(
            self.get_parameter("max_rgb_depth_dt_ms").value
        )
        self.pair_max_age_ms = float(self.get_parameter("pair_max_age_ms").value)
        self.pair_wait_sec = float(self.get_parameter("pair_wait_sec").value)
        self.owl_engine = str(
            self.get_parameter("owl_engine").value
        )
        self.sam_image_engine = str(
            self.get_parameter("sam_image_engine").value
        )
        self.sam_mask_engine = str(
            self.get_parameter("sam_mask_engine").value
        )

        for path in (
            self.owl_engine,
            self.sam_image_engine,
            self.sam_mask_engine,
        ):
            if not os.path.isfile(path):
                raise FileNotFoundError(path)

        # ------------------------------------------------------------
        # Models
        # ------------------------------------------------------------
        self.get_logger().info("Loading NanoOWL...")

        self.owl = OwlPredictor(
            "google/owlvit-base-patch32",
            image_encoder_engine=self.owl_engine,
        )

        self.get_logger().info("Loading NanoSAM...")

        self.sam = SamPredictor(
            self.sam_image_engine,
            self.sam_mask_engine,
        )

        self.get_logger().info(
            f"Models ready | NanoOWL threshold={self.threshold:.3f}"
        )

        # ------------------------------------------------------------
        # ROS I/O
        # ------------------------------------------------------------
        self.rgb_sub = self.create_subscription(
            Image,
            RGB_TOPIC,
            self.rgb_callback,
            qos_profile_sensor_data,
        )

        self.depth_sub = self.create_subscription(
            Image,
            DEPTH_TOPIC,
            self.depth_callback,
            qos_profile_sensor_data,
        )

        self.camera_info_sub = self.create_subscription(
            CameraInfo,
            CAMERA_INFO_TOPIC,
            self.camera_info_callback,
            qos_profile_sensor_data,
        )

        self.prompt_sub = self.create_subscription(
            String,
            PROMPT_TOPIC,
            self.prompt_callback,
            10,
        )

        self.detection_pub = self.create_publisher(
            String,
            DETECTION_TOPIC,
            10,
        )

        self.mask_pub = self.create_publisher(
            Image,
            MASK_TOPIC,
            qos_profile_sensor_data,
        )

        self.point_pub = self.create_publisher(
            PointStamped,
            POINT_TOPIC,
            10,
        )

        self.base_point_pub = self.create_publisher(
            PointStamped,
            BASE_POINT_TOPIC,
            10,
        )

        self.debug_pub = self.create_publisher(
            Image,
            DEBUG_TOPIC,
            qos_profile_sensor_data,
        )

        # Visualization only. A failure must not stop the detector.
        self.cloud_pubs = {}
        try:
            cloud_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                   durability=DurabilityPolicy.TRANSIENT_LOCAL)
            for name in ("object", "top_face", "table"):
                self.cloud_pubs[name] = self.create_publisher(
                    PointCloud2, f"/ur3e_vision/cloud/{name}", cloud_qos)
        except Exception as exc:
            self.get_logger().warning(f"PointCloud preview setup failed: {exc}")

        # Publish a live RGB preview with the latest clearly-marked cached
        # detection. This timer does NOT execute NanoOWL or NanoSAM.
        self.debug_timer = self.create_timer(1.0 / self.debug_fps, self.publish_live_debug)
        self.pair_timer = self.create_timer(0.05, self.retry_pending_prompt)

        # Terminal input retained only for convenient testing.
        self.prompt_thread = None
        if sys.stdin.isatty():
            self.prompt_thread = threading.Thread(
                target=self.prompt_worker,
                daemon=True,
            )
            self.prompt_thread.start()

        self.get_logger().info(f"RGB input       : {RGB_TOPIC}")
        self.get_logger().info(f"Depth input     : {DEPTH_TOPIC}")
        self.get_logger().info(f"CameraInfo input: {CAMERA_INFO_TOPIC}")
        self.get_logger().info(f"Prompt input    : {PROMPT_TOPIC}")
        self.get_logger().info(f"Detection output: {DETECTION_TOPIC}")
        self.get_logger().info(f"Mask output     : {MASK_TOPIC}")
        self.get_logger().info(f"3D point output : {POINT_TOPIC} (camera frame)")
        self.get_logger().info(f"3D base output  : {BASE_POINT_TOPIC} ({self.base_frame}; timestamped TF)")
        self.get_logger().info(f"Debug image output: {DEBUG_TOPIC} (live RGB at {self.debug_fps:.1f} FPS; cached detection is labelled STALE)")

    # ================================================================
    # RGB
    # ================================================================

    def rgb_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding="bgr8",
            )
        except Exception as exc:
            self.get_logger().error(
                f"cv_bridge error: {exc}"
            )
            return

        rgb_stamp_ns = (
            int(msg.header.stamp.sec) * 1_000_000_000
            + int(msg.header.stamp.nanosec)
        )

        with self.frame_lock:
            self.latest_bgr = frame
            self.latest_header = msg.header
            self.latest_rgb_stamp_ns = rgb_stamp_ns
            self.rgb_history.append((rgb_stamp_ns, msg.header, frame.copy()))

        self.frame_count += 1

        if self.frame_count == 1:
            h, w = frame.shape[:2]
            self.get_logger().info(
                f"RGB stream ready | {w}x{h} | {msg.encoding}"
            )

    def depth_callback(self, msg: Image):
        try:
            if msg.encoding in ("16UC1", "mono16"):
                depth_raw = self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="passthrough",
                )
                depth_m = depth_raw.astype(np.float32) * self.depth_scale_m_per_unit
            elif msg.encoding == "32FC1":
                depth_m = self.bridge.imgmsg_to_cv2(
                    msg,
                    desired_encoding="32FC1",
                ).astype(np.float32)
            else:
                self.get_logger().warning(
                    f"Unsupported depth encoding: {msg.encoding}",
                    throttle_duration_sec=2.0,
                )
                return
        except Exception as exc:
            self.get_logger().warning(
                f"Depth conversion failed: {exc}",
                throttle_duration_sec=2.0,
            )
            return

        stamp_ns = (
            int(msg.header.stamp.sec) * 1_000_000_000
            + int(msg.header.stamp.nanosec)
        )

        with self.frame_lock:
            self.latest_depth_m = depth_m
            self.latest_depth_header = msg.header
            self.latest_depth_stamp_ns = stamp_ns
            self.depth_history.append((stamp_ns, depth_m.copy()))

    def camera_info_callback(self, msg: CameraInfo):
        # K = [fx, 0, cx, 0, fy, cy, 0, 0, 1]
        K = np.asarray(msg.k, dtype=np.float64).reshape(3, 3)

        if K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            return

        with self.frame_lock:
            self.camera_K = K.copy()
            if msg.header.frame_id:
                self.camera_frame = msg.header.frame_id

    # ================================================================
    # Prompt
    # ================================================================

    def prompt_callback(self, msg: String):
        prompt = msg.data.strip()

        if prompt:
            self.submit_prompt(prompt)

    def prompt_worker(self):
        while not self.stop_event.is_set():
            try:
                prompt = input("\n>>> Object to detect: ").strip()
            except (EOFError, KeyboardInterrupt):
                return

            if self.stop_event.is_set():
                return

            if prompt:
                self.submit_prompt(prompt)

    def _choose_synchronized_pair(self):
        """Return newest viable RGB/depth pair with minimum timestamp gap.

        Keep only pairs near the newest capture time; reject old cached
        pairs when one stream stalls. Called with frame_lock held.
        """
        if not self.rgb_history or not self.depth_history:
            return None, None
        newest = max(self.rgb_history[-1][0], self.depth_history[-1][0])
        max_age_ns = int(self.pair_max_age_ms * 1_000_000)
        max_gap_ns = int(self.max_rgb_depth_dt_ms * 1_000_000)
        candidates = []
        best_seen_gap = float("inf")
        for rgb_ns, rgb_header, rgb_frame in self.rgb_history:
            if newest - rgb_ns > max_age_ns:
                continue
            for depth_ns, depth_frame in self.depth_history:
                if newest - depth_ns > max_age_ns:
                    continue
                gap = abs(rgb_ns - depth_ns)
                best_seen_gap = min(best_seen_gap, gap)
                if gap <= max_gap_ns:
                    # Prefer the smallest gap, then the newest RGB frame.
                    candidates.append((gap, -rgb_ns, rgb_header, rgb_frame,
                                       depth_ns, depth_frame))
        if not candidates:
            return None, (best_seen_gap / 1_000_000 if np.isfinite(best_seen_gap) else None)
        gap, neg_rgb_ns, header, frame, depth_ns, depth_m = min(candidates, key=lambda item: (item[0], item[1]))
        return (frame.copy(), header, depth_m.copy(), gap / 1_000_000), None

    def retry_pending_prompt(self):
        if self.pending_prompt is None:
            return
        if time.monotonic() > self.pending_prompt_deadline:
            self.get_logger().warning(
                f"No synchronized RGB/depth pair within {self.pair_wait_sec:.1f}s; "
                "prompt cancelled. Check camera stream timestamps."
            )
            self.pending_prompt = None
            return
        with self.frame_lock:
            pair, _ = self._choose_synchronized_pair()
        if pair is not None:
            prompt = self.pending_prompt
            self.pending_prompt = None
            self.submit_prompt(prompt)

    def submit_prompt(self, prompt: str):
        with self.state_lock:
            if self.busy:
                self.get_logger().warning(
                    f"BUSY - ignored prompt: {prompt!r}"
                )
                return

        with self.frame_lock:
            if self.camera_K is None:
                self.get_logger().warning("No color CameraInfo received yet.")
                return
            pair, best_gap = self._choose_synchronized_pair()
            K = self.camera_K.copy()
            camera_frame = str(self.camera_frame)

        if pair is None:
            self.pending_prompt = prompt
            self.pending_prompt_deadline = time.monotonic() + self.pair_wait_sec
            gap_label = "N/A" if best_gap is None else f"{best_gap:.1f}ms"
            self.get_logger().warning(
                f"Waiting for synchronized RGB/depth pair; closest gap={gap_label}, "
                f"threshold={self.max_rgb_depth_dt_ms:.1f}ms "
                f"(retry up to {self.pair_wait_sec:.1f}s)"
            )
            return

        frame, header, depth_m, dt_ms = pair
        # Clear an older pending prompt when a newer one was accepted.
        self.pending_prompt = None

        if depth_m.shape[:2] != frame.shape[:2]:
            self.get_logger().warning(
                f"Aligned depth size {depth_m.shape[1]}x{depth_m.shape[0]} "
                f"!= RGB size {frame.shape[1]}x{frame.shape[0]}"
            )
            return

        with self.state_lock:
            if self.busy:
                return
            self.busy = True
            self.request_id += 1
            request_id = self.request_id

        try:
            self._start_inference(frame, header, depth_m, dt_ms, K, camera_frame, prompt, request_id)
        except Exception as exc:
            with self.state_lock:
                self.busy = False
            self.get_logger().error(f"Cannot start inference: {type(exc).__name__}: {exc}")

    def _start_inference(self, frame, header, depth_m, dt_ms, K, camera_frame, prompt, request_id):
        # Do not display old bounding boxes while a new request is pending.
        with self.overlay_lock:
            self.display_result = None
            self.display_mask = None
            self.display_result_time = None
            self.display_status = f"DETECTING: {prompt}"

        # Clear old detection/mask immediately.
        self.publish_empty_mask(
            frame.shape[:2],
            header,
        )

        self.publish_detection({
            "valid": False,
            "request_id": request_id,
            "label": prompt,
            "score": 0.0,
            "bbox": [],
            "centroid_2d": [],
            "mask_pixels": 0,
            "valid_depth_pixels": 0,
            "median_depth_m": None,
            "camera_xyz_m": [],
            "camera_frame": camera_frame,
            "rgb_depth_dt_ms": float(dt_ms),
            "image_width": int(frame.shape[1]),
            "image_height": int(frame.shape[0]),
            "state": "detecting",
        })

        self.get_logger().info(
            f"Detecting {prompt!r} | request_id={request_id}"
        )

        self.publish_depth_clouds({}, header, None)

        future = self.inference_pool.submit(
            self.run_models,
            frame,
            depth_m,
            K,
            camera_frame,
            dt_ms,
            prompt,
            request_id,
            header,
        )

        # Keep the exact RGB frame used for this inference; camera continues streaming.
        future.add_done_callback(
            lambda f, rgb_frame=frame, rgb_header=header: self.inference_done(
                f, rgb_frame, rgb_header
            )
        )

    # ================================================================
    # NanoOWL + NanoSAM
    # ================================================================

    def run_models(
        self,
        color_bgr,
        depth_m,
        K,
        camera_frame,
        rgb_depth_dt_ms,
        prompt_text,
        request_id,
        header,
    ):
        color_rgb = cv2.cvtColor(
            color_bgr,
            cv2.COLOR_BGR2RGB,
        )

        # Make an explicitly writable RGB array before PIL/Torch conversion.
        color_rgb = np.ascontiguousarray(
            color_rgb.copy()
        )

        pil_image = PIL.Image.fromarray(
            color_rgb
        )

        with torch.inference_mode():
            output = self.owl.predict(
                image=pil_image,
                text=[prompt_text],
                text_encodings=None,
                threshold=self.threshold,
            )

        boxes = to_numpy(
            output.boxes
        ).astype(np.float32)

        scores = to_numpy(
            output.scores
        ).astype(np.float32)

        h, w = color_bgr.shape[:2]

        if len(boxes) == 0:
            return {
                "valid": False,
                "request_id": request_id,
                "label": prompt_text,
                "score": 0.0,
                "bbox": [],
                "centroid_2d": [],
                "mask_pixels": 0,
                "valid_depth_pixels": 0,
                "median_depth_m": None,
                "camera_xyz_m": [],
                "camera_frame": camera_frame,
                "rgb_depth_dt_ms": float(rgb_depth_dt_ms),
                "image_width": int(w),
                "image_height": int(h),
                "state": "not_found",
                "mask": None,
                "header": header,
            }

        selected = int(
            np.argmax(scores)
        )

        box = boxes[selected].copy()
        score = float(scores[selected])

        box[[0, 2]] = np.clip(
            box[[0, 2]],
            0,
            w - 1,
        )

        box[[1, 3]] = np.clip(
            box[[1, 3]],
            0,
            h - 1,
        )

        # ------------------------------------------------------------
        # NanoSAM: same bbox prompt convention as the working demo.
        # ------------------------------------------------------------
        with torch.inference_mode():
            self.sam.set_image(
                pil_image
            )

            points = np.array([
                [box[0], box[1]],
                [box[2], box[3]],
            ], dtype=np.float32)

            labels = np.array(
                [2, 3],
                dtype=np.float32,
            )

            masks, _, _ = self.sam.predict(
                points,
                labels,
            )

        mask = (
            masks[0, 0] > 0
        ).detach().cpu().numpy()

        mask = largest_component(
            mask
        )

        if not np.any(mask):
            return {
                "valid": False,
                "request_id": request_id,
                "label": prompt_text,
                "score": score,
                "bbox": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                ],
                "centroid_2d": [],
                "mask_pixels": 0,
                "valid_depth_pixels": 0,
                "median_depth_m": None,
                "camera_xyz_m": [],
                "camera_frame": camera_frame,
                "rgb_depth_dt_ms": float(rgb_depth_dt_ms),
                "image_width": int(w),
                "image_height": int(h),
                "state": "sam_empty",
                "mask": None,
                "header": header,
            }

        u, v = mask_centroid(
            mask
        )

        depth_clouds = {}
        try:
            rgbd_geometry = estimate_rgbd_geometry(mask, depth_m, K, clouds=depth_clouds)
        except Exception as exc:
            rgbd_geometry = {
                "status": "unverified", "usable_for_auto_grasp": False,
                "reason": f"RGB-D geometry failed: {type(exc).__name__}: {exc}",
            }


        # ------------------------------------------------------------
        # Mask + aligned depth -> object-only 3D points
        # ------------------------------------------------------------
        depth_mask = mask.copy()

        if self.mask_erode_px > 1:
            kernel = np.ones(
                (self.mask_erode_px, self.mask_erode_px),
                dtype=np.uint8,
            )
            depth_mask = cv2.erode(
                depth_mask.astype(np.uint8),
                kernel,
                iterations=1,
            ).astype(bool)

        valid = (
            depth_mask
            & np.isfinite(depth_m)
            & (depth_m > self.min_depth_m)
            & (depth_m < self.max_depth_m)
        )

        depth_values = depth_m[valid]

        if depth_values.size == 0:
            return {
                "valid": False,
                "request_id": request_id,
                "label": prompt_text,
                "score": score,
                "bbox": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                ],
                "centroid_2d": [float(u), float(v)],
                "mask_pixels": int(np.count_nonzero(mask)),
                "valid_depth_pixels": 0,
                "median_depth_m": None,
                "camera_xyz_m": [],
                "camera_frame": camera_frame,
                "rgb_depth_dt_ms": float(rgb_depth_dt_ms),
                "image_width": int(w),
                "image_height": int(h),
                "state": "no_depth_in_mask",
                "recognition_valid": True,
                "rgbd_geometry": rgbd_geometry,
                "_depth_clouds": depth_clouds,
                "mask": mask,
                "header": header,
            }

        median_depth = float(
            np.median(depth_values)
        )

        valid &= (
            np.abs(depth_m - median_depth)
            <= self.depth_gate_m
        )

        ys, xs = np.nonzero(valid)

        if xs.size == 0:
            return {
                "valid": False,
                "request_id": request_id,
                "label": prompt_text,
                "score": score,
                "bbox": [
                    float(box[0]),
                    float(box[1]),
                    float(box[2]),
                    float(box[3]),
                ],
                "centroid_2d": [float(u), float(v)],
                "mask_pixels": int(np.count_nonzero(mask)),
                "valid_depth_pixels": 0,
                "median_depth_m": median_depth,
                "camera_xyz_m": [],
                "camera_frame": camera_frame,
                "rgb_depth_dt_ms": float(rgb_depth_dt_ms),
                "image_width": int(w),
                "image_height": int(h),
                "state": "depth_gate_empty",
                "recognition_valid": True,
                "rgbd_geometry": rgbd_geometry,
                "_depth_clouds": depth_clouds,
                "mask": mask,
                "header": header,
            }

        z = depth_m[ys, xs].astype(
            np.float64
        )

        fx = float(K[0, 0])
        fy = float(K[1, 1])
        cx = float(K[0, 2])
        cy = float(K[1, 2])

        x = (
            (xs.astype(np.float64) - cx)
            * z
            / fx
        )
        y = (
            (ys.astype(np.float64) - cy)
            * z
            / fy
        )

        cloud_camera = np.column_stack(
            (x, y, z)
        )

        # Robust visible-surface 3D center for verification only.
        cloud_median_camera = np.median(
            cloud_camera,
            axis=0,
        )

        # Read-only geometric diagnostics. Do not replace existing camera/base
        # point outputs or trigger robot motion based on this result.
        # Diagnostic geometry: all supported object prompts; never claim a
        # true grasp orientation from a silhouette alone.
        try:
            geometry = estimate_mask_orientation(mask, K, depth_m, cloud_median_camera)
        except Exception as exc:
            geometry = {"status": "diagnostic_error", "usable_for_auto_grasp": False,
                        "reason": str(exc)}

        return {
            "valid": True,
            "recognition_valid": True,
            "grasp_geometry": geometry,
            "rgbd_geometry": rgbd_geometry,
            "_depth_clouds": depth_clouds,
            "request_id": request_id,
            "label": prompt_text,
            "score": score,
            "bbox": [
                float(box[0]),
                float(box[1]),
                float(box[2]),
                float(box[3]),
            ],
            "centroid_2d": [
                float(u),
                float(v),
            ],
            "mask_pixels": int(
                np.count_nonzero(mask)
            ),
            "valid_depth_pixels": int(xs.size),
            "median_depth_m": float(median_depth),
            "camera_xyz_m": [
                float(cloud_median_camera[0]),
                float(cloud_median_camera[1]),
                float(cloud_median_camera[2]),
            ],
            "camera_frame": camera_frame,
            "rgb_depth_dt_ms": float(rgb_depth_dt_ms),
            "image_width": int(w),
            "image_height": int(h),
            "state": "found",
            "mask": mask,
            "header": header,
        }

    def transform_camera_point_to_base(self, xyz, header, camera_frame):
        """Transform point using TF at the original RGB image timestamp.

        Runs in the inference completion thread. A zero-timeout lookup prevents
        blocking the ROS executor. Failure is reported instead of falling back
        to a transform with the wrong timestamp.
        """
        if header is None:
            raise ValueError("Missing RGB image header")
        if not camera_frame:
            raise ValueError("Missing optical camera frame")
        if header.stamp.sec == 0 and header.stamp.nanosec == 0:
            raise ValueError("RGB image timestamp is zero")

        stamp = Time.from_msg(header.stamp)
        tf = self.tf_buffer.lookup_transform(
            self.base_frame,
            camera_frame,
            stamp,
            timeout=Duration(seconds=0.0),
        )

        q = tf.transform.rotation
        quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid TF quaternion")
        quat /= norm
        qv = quat[:3]
        p = np.asarray(xyz, dtype=np.float64)
        if p.shape != (3,) or not np.all(np.isfinite(p)):
            raise ValueError("Invalid camera point")

        # Rotate by unit quaternion q: p' = p + w*t + cross(v,t),
        # t = 2*cross(v,p). Avoid a scipy dependency in the ROS node.
        t = 2.0 * np.cross(qv, p)
        rotated = p + quat[3] * t + np.cross(qv, t)
        tr = tf.transform.translation
        return rotated + np.array([tr.x, tr.y, tr.z], dtype=np.float64)

    def inference_done(self, future, rgb_frame, rgb_header):
        try:
            self._finish_inference(future, rgb_frame, rgb_header)
        except Exception as exc:
            self.get_logger().error(f"Inference completion failed: {type(exc).__name__}: {exc}")
        finally:
            with self.state_lock:
                self.busy = False

    def _finish_inference(self, future, rgb_frame, rgb_header):
        try:
            result = future.result()
        except Exception as exc:
            with self.state_lock:
                request_id = self.request_id

            result = {
                "valid": False,
                "request_id": request_id,
                "label": "",
                "score": 0.0,
                "bbox": [],
                "centroid_2d": [],
                "mask_pixels": 0,
                "valid_depth_pixels": 0,
                "median_depth_m": None,
                "camera_xyz_m": [],
                "camera_frame": "",
                "rgb_depth_dt_ms": None,
                "image_width": 0,
                "image_height": 0,
                "state": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "mask": None,
                "header": None,
            }

        depth_clouds = result.pop("_depth_clouds", {})
        tf_rgbd = None
        mask = result.pop(
            "mask",
            None,
        )
        header = result.pop(
            "header",
            None,
        )

        if (
            result.get("recognition_valid", result.get("valid", False))
            and mask is not None
        ):
            self.publish_mask(
                mask,
                header,
            )
        else:
            h = int(
                result.get("image_height", 0)
            )
            w = int(
                result.get("image_width", 0)
            )

            if h > 0 and w > 0:
                self.publish_empty_mask(
                    (h, w),
                    header,
                )

        # Preserve existing output. Add a second, independently valid output
        # only when the historical base TF is available for this RGB image.
        result["base_frame"] = self.base_frame
        result["base_xyz_m"] = []
        result["base_tf_status"] = "not_attempted"
        if header is not None:
            result["image_stamp_sec"] = (
                float(header.stamp.sec)
                + float(header.stamp.nanosec) * 1e-9
            )

        # Only publish a point for a valid current detection. Consumers MUST
        # check valid/state/request_id and freshness before commanding motion.
        if result.get("valid", False) and len(result.get("camera_xyz_m", [])) == 3:
            xyz = result["camera_xyz_m"]
            point = PointStamped()
            if header is not None:
                point.header = Header(stamp=header.stamp, frame_id=result["camera_frame"])
            point.header.frame_id = result["camera_frame"]
            point.point.x = float(xyz[0])
            point.point.y = float(xyz[1])
            point.point.z = float(xyz[2])
            self.point_pub.publish(point)

            try:
                base_xyz = self.transform_camera_point_to_base(
                    xyz, header, result["camera_frame"]
                )
                base_point = PointStamped()
                base_point.header = Header(stamp=point.header.stamp, frame_id=self.base_frame)
                base_point.header.frame_id = self.base_frame
                base_point.point.x = float(base_xyz[0])
                base_point.point.y = float(base_xyz[1])
                base_point.point.z = float(base_xyz[2])
                self.base_point_pub.publish(base_point)
                result["base_xyz_m"] = [float(v) for v in base_xyz]
                result["base_tf_status"] = "ok"
            except (TransformException, ValueError, RuntimeError) as exc:
                result["base_tf_status"] = "unavailable"
                result["base_tf_error"] = str(exc)
                self.get_logger().warning(
                    "Base point not published; historical TF unavailable at "
                    f"RGB timestamp: {exc}",
                    throttle_duration_sec=2.0,
                )

        geometry = result.get("grasp_geometry")
        if geometry and geometry.get("status") == "silhouette_candidate_only" and result.get("base_tf_status") == "ok":
            try:
                project_silhouette_axis_to_base(
                    geometry,
                    lambda xyz: self.transform_camera_point_to_base(
                        xyz, header, result["camera_frame"]
                    ),
                )
            except (TransformException, ValueError, RuntimeError) as exc:
                geometry["base_axis_status"] = "tf_unavailable"
                geometry["base_axis_error"] = str(exc)

        # RGB-D Geometry V2: historical TF.
        rgbd = result.get("rgbd_geometry")

        if rgbd is not None:
            rgbd["base_tf_status"] = "not_attempted"
            rgbd["usable_for_auto_grasp"] = False

            if (
                result.get("recognition_valid", result.get("valid", False))
                and rgbd.get("table_plane_found", False)
                and header is not None
            ):
                try:
                    stamp = Time.from_msg(header.stamp)

                    tf_rgbd = self.tf_buffer.lookup_transform(
                        self.base_frame,
                        result["camera_frame"],
                        stamp,
                        timeout=Duration(seconds=0.0),
                    )

                    transform_rgbd_geometry_to_base(
                        rgbd,
                        tf_rgbd,
                    )

                    rgbd["base_frame"] = self.base_frame

                except Exception as exc:
                    tf_rgbd = None
                    rgbd["base_tf_status"] = "unavailable"
                    rgbd["base_tf_error"] = str(exc)

        result["depth_geometry_valid"] = bool(
            rgbd and rgbd.get("base_tf_status") == "ok"
            and rgbd.get("geometry_quality") == "candidate_good"
            and not rgbd.get("quality_flags")
            and len(rgbd.get("cuboid_center_base_m", [])) == 3)
        self.publish_detection(result)
        # Publish only after the normal detection JSON, independently protected.
        self.publish_depth_clouds(depth_clouds, header, tf_rgbd)

        # Cache result for the 10 FPS debug display only.
        with self.overlay_lock:
            self.display_result = dict(result)
            self.display_mask = mask.copy() if mask is not None else None
            self.display_result_time = time.monotonic()
            self.display_status = "LAST DETECTION (NOT LIVE)"

        if result.get("valid", False):
            box = result["bbox"]
            u, v = result["centroid_2d"]

            xyz = result.get("camera_xyz_m", [])
            xyz_text = (
                f"[{xyz[0]:+.4f}, {xyz[1]:+.4f}, {xyz[2]:+.4f}]"
                if len(xyz) == 3
                else "[]"
            )

            self.get_logger().info(
                f"FOUND {result['label']!r} | "
                f"score={result['score']:.3f} | "
                f"bbox=[{box[0]:.1f}, {box[1]:.1f}, "
                f"{box[2]:.1f}, {box[3]:.1f}] | "
                f"centroid=({u:.1f}, {v:.1f}) | "
                f"mask_pixels={result['mask_pixels']} | "
                f"depth_pixels={result.get('valid_depth_pixels', 0)} | "
                f"median_depth={result.get('median_depth_m', 0.0):.4f} m | "
                f"{result.get('camera_frame', 'camera')}: {xyz_text} m | "
                f"rgb_depth_dt={result.get('rgb_depth_dt_ms', 0.0):.1f} ms | "
                f"base_tf={result.get('base_tf_status', 'not_attempted')} | "
                f"base_xyz={result.get('base_xyz_m', [])} | "
                f"silhouette_yaw_deg={result.get('grasp_geometry', {}).get('silhouette_axis_base_yaw_deg', 'N/A')} "
                f"(NOT a verified grasp angle)"
            )
        else:
            self.get_logger().warning(
                f"{result.get('state', 'not_found').upper()} "
                f"{result.get('label', '')!r}"
            )

            if "error" in result:
                self.get_logger().error(
                    result["error"]
                )

    def publish_live_debug(self):
        """Refresh video preview without running any AI inference."""
        if self.debug_pub.get_subscription_count() == 0:
            return
        try:
            with self.frame_lock:
                if self.latest_bgr is None:
                    return
                # Renderer copies before drawing; callback replaces, never mutates, this frame.
                frame = self.latest_bgr
                header = self.latest_header

            with self.overlay_lock:
                result = dict(self.display_result) if self.display_result is not None else None
                mask = self.display_mask  # immutable after caching
                result_time = self.display_result_time
                status = self.display_status

            age_sec = None
            if result_time is not None:
                age_sec = max(0.0, time.monotonic() - result_time)

            output = render_live_overlay(frame, result, mask, status, age_sec)
            output = np.ascontiguousarray(output, dtype=np.uint8)
            if output.ndim != 3 or output.shape[2] != 3:
                raise ValueError(f"Invalid BGR frame shape: {output.shape}")

            h, w = output.shape[:2]
            msg = Image()
            if header is not None:
                msg.header = header
            msg.height = int(h)
            msg.width = int(w)
            msg.encoding = "bgr8"
            msg.is_bigendian = 0
            msg.step = int(w * 3)
            msg.data = output.tobytes()
            self.debug_pub.publish(msg)
        except Exception:
            import traceback
            self.get_logger().error(
                "Live debug publish failed:\n" + traceback.format_exc(),
                throttle_duration_sec=3.0,
            )

    # ================================================================
    # Publishers
    # ================================================================

    def publish_depth_clouds(self, clouds, header, transform):
        """Read-only cached measured XYZ in base frame, never part of JSON."""
        for name, pub in self.cloud_pubs.items():
            try:
                xyz = np.empty((0, 3), dtype=np.float64)
                if transform is not None and name in clouds:
                    xyz = np.asarray(clouds[name], dtype=np.float64).reshape(-1, 3)
                    q = transform.transform.rotation
                    quat = np.array([q.x, q.y, q.z, q.w], dtype=np.float64)
                    norm = np.linalg.norm(quat)
                    if not np.isfinite(norm) or norm < 1e-8:
                        raise ValueError("Invalid cloud TF quaternion")
                    quat /= norm
                    t = 2.0 * np.cross(quat[:3], xyz)
                    tr = transform.transform.translation
                    xyz = xyz + quat[3]*t + np.cross(quat[:3], t) + [tr.x,tr.y,tr.z]
                    xyz = xyz[np.isfinite(xyz).all(axis=1)]
                packed = np.ascontiguousarray(xyz, dtype='<f4')
                msg = PointCloud2()
                msg.header = Header(frame_id=self.base_frame)
                if header is not None:
                    msg.header.stamp = header.stamp
                msg.height = 1
                msg.width = len(packed)
                msg.fields = [PointField(name=key, offset=4*i,
                                         datatype=PointField.FLOAT32, count=1)
                              for i, key in enumerate(('x','y','z'))]
                msg.is_bigendian = False
                msg.point_step = 12
                msg.row_step = 12*msg.width
                msg.is_dense = True
                msg.data = array("B", packed.tobytes())
                pub.publish(msg)
            except Exception as exc:
                self.get_logger().warning(f"PointCloud {name} preview failed: {exc}")

    def publish_detection(self, data: dict):
        data.setdefault("recognition_valid", bool(data.get("valid", False)))
        data.setdefault("depth_geometry_valid", False)
        msg = String()
        msg.data = json.dumps(
            data,
            separators=(",", ":"),
        )
        self.detection_pub.publish(
            msg
        )

    def publish_mask(
        self,
        mask,
        header,
    ):
        mask_u8 = (
            mask.astype(np.uint8) * 255
        )

        msg = self.bridge.cv2_to_imgmsg(
            mask_u8,
            encoding="mono8",
        )

        if header is not None:
            msg.header = header

        self.mask_pub.publish(
            msg
        )

    def publish_empty_mask(
        self,
        shape_hw,
        header,
    ):
        h, w = shape_hw

        empty = np.zeros(
            (h, w),
            dtype=np.uint8,
        )

        msg = self.bridge.cv2_to_imgmsg(
            empty,
            encoding="mono8",
        )

        if header is not None:
            msg.header = header

        self.mask_pub.publish(
            msg
        )

    # ================================================================
    # Cleanup
    # ================================================================

    def cleanup(self):
        self.stop_event.set()

        try:
            self.inference_pool.shutdown(
                wait=False,
                cancel_futures=True,
            )
        except Exception:
            pass

        # Stop the TF listener executor before destroying its dedicated node.
        # Keep this separate from the detector's rclpy.spin(node) executor.
        try:
            executor = getattr(self.tf_listener, "executor", None)
            if executor is not None:
                executor.shutdown()
        except Exception as exc:
            self.get_logger().warning(f"TF listener shutdown: {exc}")
        try:
            thread = getattr(self.tf_listener, "thread", None)
            if thread is not None:
                thread.join(timeout=2.0)
        except Exception:
            pass
        try:
            self.tf_node.destroy_node()
        except Exception:
            pass


def main(args=None):
    rclpy.init(args=args)

    node = NanoOwlNanoSamRosPublisher()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cleanup()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()



