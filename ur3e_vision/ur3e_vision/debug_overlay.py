"""Render NanoOWL/NanoSAM result onto the RGB frame used for inference.

This module only visualizes results. It does not modify detections or robot commands.
"""

import cv2
import numpy as np


def render_detection(frame_bgr, result, mask=None):
    """Return an annotated BGR frame for publication as sensor_msgs/Image."""
    image = frame_bgr.copy()
    h, w = image.shape[:2]
    state = str(result.get("state", "unknown"))
    label = str(result.get("label", ""))
    score = float(result.get("score") or 0.0)
    found = bool(result.get("recognition_valid", result.get("valid", False)))

    if mask is not None and np.shape(mask) == (h, w) and np.any(mask):
        mask_bool = np.asarray(mask, dtype=bool)
        overlay = image.copy()
        overlay[mask_bool] = (40, 205, 80)  # BGR green
        image = cv2.addWeighted(image, 0.58, overlay, 0.42, 0.0)
        contours, _ = cv2.findContours(
            (mask_bool.astype(np.uint8) * 255),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(image, contours, -1, (0, 255, 255), 2)

    bbox = result.get("bbox") or []
    if len(bbox) == 4:
        x1, y1, x2, y2 = (int(round(float(v))) for v in bbox)
        x1, x2 = sorted((max(0, min(w - 1, x1)), max(0, min(w - 1, x2))))
        y1, y2 = sorted((max(0, min(h - 1, y1)), max(0, min(h - 1, y2))))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 220, 30), 2)

    uv = result.get("centroid_2d") or []
    if len(uv) == 2:
        u, v = (int(round(float(a))) for a in uv)
        if 0 <= u < w and 0 <= v < h:
            cv2.drawMarker(image, (u, v), (0, 40, 255), cv2.MARKER_CROSS, 20, 2)

    lines = [
        (f"{label}  score={score:.3f}  [{state.upper()}]" if label else f"[{state.upper()}]"),
    ]
    xyz = result.get("camera_xyz_m") or []
    if found and len(xyz) == 3:
        lines.append(f"Surface XYZ (not grasp): {xyz[0]:+.4f}, {xyz[1]:+.4f}, {xyz[2]:+.4f} m")
        d = result.get("median_depth_m")
        if d is not None:
            lines.append(f"Depth Z: {float(d):.3f} m | mask: {int(result.get('mask_pixels', 0))} px")
    else:
        lines.append("No valid 3D point (camera frame only)")

    g = result.get("rgbd_geometry") or {}
    center = g.get("cuboid_center_base_m") or []
    if len(center) == 3:
        lines.append("Depth center base: " + ", ".join(f"{1000*v:+.1f}" for v in center) + " mm")
    elif found:
        lines.append("Depth center unavailable (no grasp)")

    # Dark label panel keeps text readable on bright table backgrounds.
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.5, min(0.8, w / 1600.0))
    thickness = 2
    line_height = int(33 * scale + 7)
    panel_h = 12 + line_height * len(lines)
    panel_w = min(w, max(cv2.getTextSize(t, font, scale, thickness)[0][0] for t in lines) + 24)
    cv2.rectangle(image, (0, 0), (panel_w, panel_h), (22, 22, 22), -1)
    for i, text in enumerate(lines):
        cv2.putText(image, text, (12, 10 + (i + 1) * line_height - 7),
                    font, scale, (245, 245, 245), thickness, cv2.LINE_AA)
    return image


def render_live_overlay(frame_bgr, last_result=None, mask=None, status="NO DETECTION YET", age_sec=None):
    """Live RGB with explicitly stale last-request overlays.

    Last bounding box / XYZ is a historical snapshot, not live tracking.
    """
    if last_result is not None:
        image = render_detection(frame_bgr, last_result, mask)
    else:
        image = frame_bgr.copy()

    h, w = image.shape[:2]
    if age_sec is not None:
        status = f"{status} | age={age_sec:.1f}s"
    # Clear, high-contrast warning along bottom, outside original top panel.
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.48, min(0.7, w / 1800.0))
    cv2.rectangle(image, (0, max(0, h - 35)), (w - 1, h - 1), (16, 16, 16), -1)
    cv2.putText(image, f"LIVE RGB | {status}", (10, h - 11),
                font, scale, (0, 215, 255), 2, cv2.LINE_AA)
    return image


