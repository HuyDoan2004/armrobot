"""RGB-D Geometry V2.

Table-relative top-face estimation and 3D rectangle fitting.
Diagnostic only. Never authorizes robot motion.
"""

import cv2
import numpy as np


def _points(depth, mask, K, max_points=2200):
    yy, xx = np.nonzero(
        mask
        & np.isfinite(depth)
        & (depth > 0.1)
        & (depth < 2.0)
    )

    if max_points is not None and len(xx) > max_points:
        keep = np.linspace(
            0, len(xx) - 1,
            max_points,
            dtype=np.int64,
        )
        yy, xx = yy[keep], xx[keep]

    z = depth[yy, xx].astype(np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])

    return np.column_stack((
        (xx - cx) * z / fx,
        (yy - cy) * z / fy,
        z,
    ))


def _plane(points, seed=22, threshold=0.002, n_iter=90):
    if len(points) < 80:
        return None

    rng = np.random.default_rng(seed)
    best = np.empty(0, dtype=int)

    for _ in range(n_iter):
        a, b, c = points[
            rng.choice(len(points), 3, replace=False)
        ]

        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)

        if norm < 1e-10:
            continue

        normal /= norm

        inliers = np.flatnonzero(
            np.abs((points - a) @ normal) < threshold
        )

        if len(inliers) > len(best):
            best = inliers

    if len(best) < max(65, int(len(points) * 0.35)):
        return None

    q = points[best]
    center = q.mean(axis=0)

    _, _, vt = np.linalg.svd(
        q - center,
        full_matrices=False,
    )

    normal = vt[-1]

    residual = (points - center) @ normal

    inliers = np.flatnonzero(
        np.abs(residual) < threshold
    )

    if len(inliers) < 65:
        return None

    q = points[inliers]
    center = q.mean(axis=0)

    _, _, vt = np.linalg.svd(
        q - center,
        full_matrices=False,
    )

    normal = vt[-1]

    residual = (q - center) @ normal

    return {
        "centroid": center,
        "normal": normal,
        "points": q,
        "inlier_ratio": float(
            len(inliers) / len(points)
        ),
        "rms_m": float(
            np.sqrt(np.mean(residual ** 2))
        ),
    }


def _plane_basis(normal):
    ref = np.array([1.0, 0.0, 0.0])

    if abs(np.dot(ref, normal)) > 0.9:
        ref = np.array([0.0, 1.0, 0.0])

    u = ref - np.dot(ref, normal) * normal
    u /= np.linalg.norm(u)

    v = np.cross(normal, u)
    v /= np.linalg.norm(v)

    return u, v


def estimate_rgbd_geometry(mask, depth_m, K, clouds=None):
    # Optional private NumPy snapshots; never include arrays in detection JSON.
    if clouds is not None:
        clouds.clear()
    out = {
        "version": 2,
        "status": "unverified",
        "usable_for_auto_grasp": False,
        "method": "depth cluster + table RANSAC + 3D rectangle",
        "base_tf_status": "not_attempted",
        "top_plane_found": False,
        "table_plane_found": False,
    }

    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float32)
    K = np.asarray(K, dtype=np.float64)

    if mask.ndim != 2 or mask.shape != depth.shape:
        out["reason"] = "Invalid mask/depth shape"
        return out

    if (
        K.shape != (3, 3)
        or not np.isfinite(K).all()
        or K[0, 0] <= 0
        or K[1, 1] <= 0
    ):
        out["reason"] = "Invalid intrinsics"
        return out

    mask_u8 = mask.astype(np.uint8)

    # --------------------------------------------------
    # 1. Estimate local tabletop using background pixels
    # --------------------------------------------------

    inner = cv2.dilate(
        mask_u8,
        np.ones((25, 25), np.uint8),
    ).astype(bool)

    outer = cv2.dilate(
        mask_u8,
        np.ones((95, 95), np.uint8),
    ).astype(bool)

    background = outer & ~inner

    bg = _points(depth, background, K)

    table = _plane(
        bg,
        seed=29,
        threshold=0.0025,
    )

    out["background_pixels"] = int(len(bg))

    if table is None:
        out["reason"] = "Table plane unavailable"
        return out

    if clouds is not None:
        clouds["table"] = table["points"]

    table_point = table["centroid"]
    table_normal = table["normal"].copy()

    # Orient normal toward camera.
    if np.dot(table_normal, -table_point) < 0:
        table_normal = -table_normal

    out.update({
        "table_plane_found": True,
        "table_plane_point_camera_m":
            table_point.tolist(),
        "table_plane_normal_camera":
            table_normal.tolist(),
        "table_plane_rms_mm":
            round(table["rms_m"] * 1000, 3),
        "table_inlier_ratio":
            round(table["inlier_ratio"], 4),
    })

    # --------------------------------------------------
    # 2. Recover object point cloud
    # --------------------------------------------------

    # AI mask is an association seed, NOT the geometric boundary.
    # Recover elevated depth components within a padded rectangular search ROI.
    ys, xs = np.nonzero(mask)
    if not len(xs):
        out["reason"] = "Empty selection mask"
        return out
    pad = 12
    y0, y1 = max(0, int(ys.min())-pad), min(depth.shape[0], int(ys.max())+pad+1)
    x0, x1 = max(0, int(xs.min())-pad), min(depth.shape[1], int(xs.max())+pad+1)
    roi = depth[y0:y1, x0:x1]
    yy, xx = np.indices(roi.shape)
    z = roi.astype(np.float64)
    good = np.isfinite(z) & (z > 0.1) & (z < 2.0)
    xyz = np.stack(((xx+x0-K[0,2])*z/K[0,0],
                    (yy+y0-K[1,2])*z/K[1,1], z), axis=-1)
    height_map = (xyz - table_point) @ table_normal
    elevated = good & (height_map > 0.005) & (height_map < 0.080)
    # Close small gaps for connectivity only; all exported points are measured.
    linked = cv2.morphologyEx(elevated.astype(np.uint8), cv2.MORPH_CLOSE,
                             np.ones((3,3), np.uint8))
    count, labels = cv2.connectedComponents(linked, connectivity=8)
    seed = mask[y0:y1, x0:x1] & elevated
    scores = np.bincount(labels[seed], minlength=count)
    scores[0] = 0
    if count < 2 or int(scores.max()) < 100:
        out["reason"] = "No elevated depth cluster associated with target"
        return out
    best = int(np.argmax(scores))
    others = scores.copy(); others[best] = 0
    if int(others.max()) >= 0.6 * int(scores[best]):
        out["reason"] = "Ambiguous depth clusters in target ROI"
        return out
    selected_cluster = elevated & (labels == best)
    object_points = xyz[selected_cluster]
    object_heights = height_map[selected_cluster]
    out["object_pixels"] = int(len(object_points))
    out["depth_cluster_count"] = int(count-1)
    out["depth_cluster_seed_overlap"] = int(scores[best])
    if clouds is not None:
        clouds["object"] = object_points
    if len(object_points) < 100:
        out["reason"] = "Insufficient object points"
        return out

    # --------------------------------------------------
    # 3. Select top face using table-relative height
    # --------------------------------------------------

    height_ref = float(
        np.quantile(object_heights, 0.85)
    )

    height_band = 0.0025

    selected = (
        np.abs(object_heights - height_ref)
        <= height_band
    )

    candidates = object_points[selected]

    out["top_candidate_pixels"] = int(
        len(candidates)
    )

    if len(candidates) < 100:
        out["reason"] = "Insufficient top-face points"
        return out

    sample = candidates

    if len(sample) > 2200:
        indices = np.linspace(
            0, len(sample) - 1,
            2200,
            dtype=np.int64,
        )

        sample = sample[indices]

    top = _plane(
        sample,
        seed=22,
        threshold=0.0018,
    )

    if top is None:
        out["reason"] = "Top plane unavailable"
        return out

    top_point = top["centroid"]
    top_normal = top["normal"].copy()

    if np.dot(top_normal, table_normal) < 0:
        top_normal = -top_normal

    alignment = float(
        np.dot(top_normal, table_normal)
    )

    out.update({
        "top_plane_found": True,
        "top_plane_rms_mm":
            round(top["rms_m"] * 1000, 3),
        "top_inlier_ratio":
            round(top["inlier_ratio"], 4),
        "plane_normal_alignment":
            round(alignment, 4),
        "top_plane_normal_camera":
            top_normal.tolist(),
    })

    if alignment < 0.93:
        out["reason"] = "Top/table plane mismatch"
        return out

    height = float(
        np.dot(
            top_point - table_point,
            table_normal,
        )
    )

    if not 0.005 <= height <= 0.080:
        out["reason"] = "Invalid object height"
        return out

    # --------------------------------------------------
    # 4. Recover the visible top-face support
    # --------------------------------------------------

    plane_distance = np.abs(
        (object_points - top_point) @ top_normal
    )

    top_selected = (
        (plane_distance <= 0.0018)
        & (
            np.abs(object_heights - height)
            <= 0.0035
        )
    )

    top_points = object_points[top_selected]

    if clouds is not None:
        clouds["top_face"] = top_points

    if len(top_points) < 100:
        out["reason"] = "Insufficient planar support"
        return out

    # --------------------------------------------------
    # 5. Fit metric rectangle in the actual top plane
    # --------------------------------------------------

    u, v = _plane_basis(top_normal)

    relative = top_points - top_point

    uv = np.column_stack((
        relative @ u,
        relative @ v,
    )).astype(np.float32)

    hull = cv2.convexHull(uv)

    if len(hull) < 4:
        out["reason"] = "Degenerate top-face hull"
        return out

    rect = cv2.minAreaRect(hull)

    center_uv = np.asarray(
        rect[0],
        dtype=np.float64,
    )

    width, length = rect[1]
    area = float(width * length)

    if area <= 1e-8:
        out["reason"] = "Degenerate rectangle"
        return out

    corners_uv = cv2.boxPoints(
        rect
    ).astype(np.float64)

    center = (
        top_point
        + center_uv[0] * u
        + center_uv[1] * v
    )

    corners = (
        top_point[None, :]
        + corners_uv[:, 0, None] * u[None, :]
        + corners_uv[:, 1, None] * v[None, :]
    )

    edges = (
        np.roll(corners, -1, axis=0) - corners
    )

    edge_lengths = np.linalg.norm(
        edges, axis=1
    )

    axis = edges[np.argmax(edge_lengths)]
    axis /= np.linalg.norm(axis)

    fill_ratio = float(
        cv2.contourArea(hull) / area
    )

    support_ratio = float(
        len(top_points) / len(object_points)
    )

    height = float(
        np.dot(
            center - table_point,
            table_normal,
        )
    )

    # --------------------------------------------------
    # 6. Geometry quality diagnostics
    # --------------------------------------------------

    flags = []

    if table["rms_m"] > 0.0015:
        flags.append("high_table_residual")

    if table["inlier_ratio"] < 0.65:
        flags.append("low_table_inlier_ratio")

    if top["rms_m"] > 0.0012:
        flags.append("high_top_residual")

    if top["inlier_ratio"] < 0.65:
        flags.append("low_top_inlier_ratio")

    if alignment < 0.98:
        flags.append("top_table_not_parallel")

    if fill_ratio < 0.75:
        flags.append("low_rectangle_fill")

    if support_ratio < 0.20:
        flags.append("low_top_support")

    if not (
        0.005 <= width <= 0.15
        and 0.005 <= length <= 0.15
    ):
        flags.append("implausible_dimensions")

    if not 0.005 <= height <= 0.080:
        flags.append("implausible_height")

    out.update({
        # Preserve the existing success status.
        "status": "candidate_planes_found",

        "rectangle_found": True,

        "top_center_camera_m":
            center.tolist(),

        "top_plane_centroid_camera_m":
            top_point.tolist(),

        "top_corners_camera_m":
            corners.tolist(),

        "top_axis_camera":
            axis.tolist(),

        "top_dimensions_mm": [
            round(float(width * 1000), 3),
            round(float(length * 1000), 3),
        ],

        "candidate_height_mm":
            round(height * 1000, 3),

        "object_dimensions_mm": [
            round(float(width * 1000), 3),
            round(float(length * 1000), 3),
            round(height * 1000, 3),
        ],

        "top_support_points":
            int(len(top_points)),

        "top_support_ratio":
            round(support_ratio, 4),

        "top_hull_fill_ratio":
            round(fill_ratio, 4),

        "geometry_quality":
            "candidate_good"
            if not flags
            else "candidate_warning",

        "quality_flags": flags,

        "reason":
            "Diagnostic geometry; physical validation required",
    })

    return out


def transform_rgbd_geometry_to_base(geometry, transform):
    """Transform geometry using one historical TF."""

    geometry["base_tf_status"] = "unavailable"
    geometry["usable_for_auto_grasp"] = False

    if not geometry.get("table_plane_found", False):
        geometry["base_tf_status"] = "not_attempted"
        return geometry

    q = transform.transform.rotation
    tr = transform.transform.translation

    quat = np.array(
        [q.x, q.y, q.z, q.w],
        dtype=np.float64,
    )

    norm = np.linalg.norm(quat)

    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid TF quaternion")

    quat /= norm

    translation = np.array(
        [tr.x, tr.y, tr.z],
        dtype=np.float64,
    )

    if not np.isfinite(translation).all():
        raise ValueError("Invalid TF translation")

    def rotate(vector):
        vector = np.asarray(
            vector,
            dtype=np.float64,
        )

        t = 2.0 * np.cross(
            quat[:3], vector
        )

        return (
            vector
            + quat[3] * t
            + np.cross(quat[:3], t)
        )

    def point_to_base(point):
        return rotate(point) + translation

    # --------------------------------------------------
    # Table plane in base_link
    # --------------------------------------------------

    table_point = point_to_base(
        geometry["table_plane_point_camera_m"]
    )

    table_normal = rotate(
        geometry["table_plane_normal_camera"]
    )

    table_normal /= np.linalg.norm(table_normal)

    if table_normal[2] < 0:
        table_normal = -table_normal

    d = -float(
        np.dot(table_normal, table_point)
    )

    table_tilt = float(
        np.degrees(
            np.arccos(
                np.clip(table_normal[2], -1.0, 1.0)
            )
        )
    )

    geometry.update({
        "table_plane_point_base_m":
            table_point.tolist(),

        "table_normal_base":
            table_normal.tolist(),

        "table_plane_base": [
            float(table_normal[0]),
            float(table_normal[1]),
            float(table_normal[2]),
            d,
        ],

        "table_tilt_base_deg":
            round(table_tilt, 4),
    })

    if not geometry.get("rectangle_found", False):
        geometry["base_tf_status"] = "ok"
        return geometry

    # --------------------------------------------------
    # Top-face geometry in base_link
    # --------------------------------------------------

    center = point_to_base(
        geometry["top_center_camera_m"]
    )

    corners = [
        point_to_base(p).tolist()
        for p in geometry["top_corners_camera_m"]
    ]

    top_normal = rotate(
        geometry["top_plane_normal_camera"]
    )

    if np.dot(top_normal, table_normal) < 0:
        top_normal = -top_normal

    axis = rotate(
        geometry["top_axis_camera"]
    )

    yaw = None
    yaw_mod90 = None

    if np.linalg.norm(axis[:2]) > 1e-8:
        yaw = float(
            np.degrees(
                np.arctan2(axis[1], axis[0])
            )
        ) % 180.0

        yaw_mod90 = yaw % 90.0

    table_z = None

    if abs(table_normal[2]) > 1e-6:
        table_z = float(
            -(
                table_normal[0] * center[0]
                + table_normal[1] * center[1]
                + d
            ) / table_normal[2]
        )

    # Reconstruct cuboid from measured top rectangle and tabletop plane.
    # Project along table normal, not along camera optical Z.
    corners_array = np.asarray(corners, dtype=np.float64)
    heights = corners_array @ table_normal + d
    bottom = corners_array - heights[:, None] * table_normal
    volume_center = (corners_array.mean(axis=0) + bottom.mean(axis=0)) / 2.0
    edges = np.roll(corners_array, -1, axis=0) - corners_array
    edges -= (edges @ table_normal)[:, None] * table_normal
    lengths = np.linalg.norm(edges, axis=1)
    if np.isfinite(lengths).all() and np.min(lengths) > 1e-6 and np.min(heights) > 0:
        # Parallel jaws: close across the shorter measured dimension.
        closing_axis = edges[int(np.argmin(lengths))] / np.min(lengths)
        geometry.update({
            "cuboid_center_base_m": volume_center.tolist(),
            "bottom_corners_base_m": bottom.tolist(),
            "jaw_closing_axis_base": closing_axis.tolist(),
            "jaw_closing_yaw_base_deg": float(np.degrees(np.arctan2(closing_axis[1], closing_axis[0])) % 180.0),
            "jaw_span_mm": float(np.min(lengths) * 1000.0),
            "approach_axis_base": (-table_normal).tolist(),
        })

    else:
        geometry["geometry_quality"] = "candidate_warning"
        geometry.setdefault("quality_flags", []).append("invalid_cuboid")

    geometry.update({
        "base_tf_status": "ok",

        "top_center_base_m":
            center.tolist(),

        "top_corners_base_m":
            corners,

        "top_normal_base":
            top_normal.tolist(),

        "top_axis_base":
            axis.tolist(),

        "top_yaw_base_deg":
            yaw,

        "top_yaw_mod90_deg":
            yaw_mod90,

        "table_z_at_top_center_m":
            table_z,

        "top_height_along_base_z_mm":
            None if table_z is None
            else round(
                (center[2] - table_z) * 1000,
                3,
            ),
    })

    return geometry

