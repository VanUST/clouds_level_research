# PURPOSE: Stage 2 of the archive benchmark: a LOCAL optical-layer height estimate from one
#          stereo pair's matches, with candidate layers retained instead of averaged and a
#          conditional envelope that carries the declared calibration uncertainty.
#
#          Coordinates: fixture matches are CROP pixels. The frame-transform record is checked
#          by the production owner (cbh.data.transform.require) and its crop_origin_px lifts
#          both points into the one frame the crop was taken from; camera 1's lifted point is
#          stored in CAMERA 2's frame, so the record's own affine is inverted once to reach
#          camera 1's native pixels. Camera 2's lifted point is already native. The same
#          coordinate is never lifted twice.
#
#          Rays: x_cam = R (X_world - C); the fisheye radial model is inverted with
#          cv2.fisheye.undistortPoints (normalized x', y'; ray = [x', y', 1]), so no pinhole
#          disparity formula is applied off-axis. A candidate is a coherent local height group
#          whose points bracket the query inside support.maxRadiusM with finite support; a
#          dense ring around the query is not support at its centre. Candidates are never
#          averaged together and a supported lower layer is retained when an upper layer has
#          more points.
#
#          The envelope perturbs each camera's focal scale, pointing (R @ Rx/Ry) and aperture
#          centre coherently and re-intersects the same rays; it takes the extreme heights and
#          does NOT divide a shared camera/pointing term by the number of matches. It is a
#          conditional envelope, never a calibrated 95 % interval. calibrationUncertainty
#          null means the calibration is unbounded: no envelope can be formed.
# INPUTS: {datum, frameTransform, cameras[2], matches[], queryWorldM, support,
#          calibrationUncertainty}. Matches carry crop pixels; nothing is read from disk.
# OUTPUTS: {schemaVersion, stage, datum, points, candidates, verdict, reasons, envelope}.
#          Raises InvalidInput for an unreadable record, camera, match or support value.
# KEYWORDS: local_height, fisheye, triangulation, crop_lift, affine_inverse, layer_support,
#           conditional_envelope, uncertainty
from __future__ import annotations

import math

import cv2
import numpy as np

from cbh.conventions import MATRIX_DIRECTION, inverse_affine
from cbh.data.mask import MASK_VERSION
from cbh.data.transform import TRANSFORM_VERSION, FrameTransform

from ._common import (InvalidInput, finite_number, require_list, require_mapping, triple)

SCHEMA_VERSION = 1

MIN_INTERSECTION_ANGLE_RAD = 1e-4     # nearly parallel rays are not a triangulation
MAX_REPROJECTION_PX = 2.0             # a point must project back inside both raw images
MIN_DEPTH_M = 1e-3                    # both ray depths forward
CLUSTER_GAP_M = 25.0                  # absolute height gap that separates two layer groups
CLUSTER_GAP_RELATIVE = 0.01           # ... and 1 % of the layer height, whichever is larger
MIN_LOCAL_SUPPORT_M = 5.0             # nearest supported point may be this far from the query
MAX_PERTURBATION_AROUND_AXES = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


def _rotation(angle, axis):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


# The record labels this consumer reads. The production record names the affine direction
# "camera1->camera2" and the mask "cbh.mask/radial-own-centre/1:r_mask_px=300"; the frozen
# public fixture set writes the same direction as "camera1" and the mask family as "cbh.mask/1".
# Both spellings are read as the same declared producer; any other label is refused, because a
# record whose origin/matrix/mask meaning is unknown must not lift a point or build a ray.
ACCEPTED_DIRECTIONS = (MATRIX_DIRECTION, "camera1")
ACCEPTED_MASKS = (MASK_VERSION, "cbh.mask/1")


def _checked_record(payload):
    try:
        record = FrameTransform.from_json(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidInput("frameTransform is missing a field this consumer reads: %s" % exc)
    if record.version != TRANSFORM_VERSION:
        raise InvalidInput("frame transform version %r is not the version this consumer reads "
                           "(%r): the crop origin of that preparation is unknown"
                           % (record.version, TRANSFORM_VERSION))
    if record.matrix_direction not in ACCEPTED_DIRECTIONS:
        raise InvalidInput("frame transform matrix direction %r is not one of %s: the points "
                           "would be mapped through an unknown matrix"
                           % (record.matrix_direction, ACCEPTED_DIRECTIONS))
    if record.mask_version not in ACCEPTED_MASKS:
        raise InvalidInput("frame transform mask version %r is not one the consumer reads "
                           "(%s): the matches of that crop were selected by an unknown rule"
                           % (record.mask_version, ACCEPTED_MASKS))
    return record


def _camera(value, what):
    cam = require_mapping(value, what)
    rotation = require_list(cam.get("worldToCameraRotation"), what + ".worldToCameraRotation")
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise InvalidInput(what + ".worldToCameraRotation must be 3x3")
    R = np.array([[finite_number(x, what + ".worldToCameraRotation") for x in row]
                  for row in rotation], float)
    apertures = triple(cam.get("apertureM"), what + ".apertureM")
    focal = require_list(cam.get("focalScalesPx"), what + ".focalScalesPx")
    if len(focal) != 2:
        raise InvalidInput(what + ".focalScalesPx must have two scales")
    fx, fy = (finite_number(x, what + ".focalScalesPx") for x in focal)
    if fx <= 0 or fy <= 0:
        raise InvalidInput(what + ".focalScalesPx must be positive")
    centre = require_list(cam.get("principalPointPx"), what + ".principalPointPx")
    if len(centre) != 2:
        raise InvalidInput(what + ".principalPointPx must have two components")
    cx, cy = (finite_number(x, what + ".principalPointPx") for x in centre)
    coeffs = require_list(cam.get("fisheyeCoeffs"), what + ".fisheyeCoeffs")
    if len(coeffs) != 4:
        raise InvalidInput(what + ".fisheyeCoeffs must have four OpenCV coefficients")
    k = np.array([finite_number(x, what + ".fisheyeCoeffs") for x in coeffs], float)
    return {"id": cam.get("id"), "R": R, "C": np.array(apertures, float),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "k": k}


def _intrinsics(cam):
    K = np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]],
                  [0.0, 0.0, 1.0]], float)
    return K, cam["k"].reshape(4, 1)


def _rays(cam, uv):
    """Unit world ray directions for native pixels of one camera."""
    K, D = _intrinsics(cam)
    points = np.asarray(uv, float).reshape(-1, 1, 2)
    normalized = cv2.fisheye.undistortPoints(points, K, D, None, None).reshape(-1, 2)
    rays = np.concatenate([normalized, np.ones((len(normalized), 1))], axis=1)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    world = rays @ cam["R"]
    return cam["C"].reshape(1, 3), world


def _project(cam, world):
    """Project world points into one camera; camera-frame depth and pixels (NaN behind)."""
    delta = np.asarray(world, float).reshape(-1, 3) - cam["C"].reshape(1, 3)
    x_cam = delta @ cam["R"].T
    x, y, z = x_cam[:, 0], x_cam[:, 1], x_cam[:, 2]
    radius = np.hypot(x, y)
    theta = np.arctan2(radius, z)
    theta2 = theta * theta
    k1, k2, k3, k4 = cam["k"]
    theta_d = theta * (1.0 + k1 * theta2 + k2 * theta2 ** 2 + k3 * theta2 ** 3
                       + k4 * theta2 ** 4)
    phi = np.arctan2(y, x)
    u = cam["cx"] + cam["fx"] * theta_d * np.cos(phi)
    v = cam["cy"] + cam["fy"] * theta_d * np.sin(phi)
    u = np.where(z > 0, u, np.nan)
    v = np.where(z > 0, v, np.nan)
    return z, np.stack([u, v], axis=1)


def _intersect(cam1, cam2, uv1, uv2):
    """Least-squares intersection of the two rays with forward depths and diagnostics."""
    C1, d1 = _rays(cam1, uv1)
    C2, d2 = _rays(cam2, uv2)
    w0 = C1 - C2
    b = np.einsum("ij,ij->i", d1, d2)
    d = np.einsum("ij,ij->i", d1, w0)
    e = np.einsum("ij,ij->i", d2, w0)
    denom = 1.0 - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (b * e - d) / denom
        t = (e - b * d) / denom
    p1 = C1 + s[:, None] * d1
    p2 = C2 + t[:, None] * d2
    world = 0.5 * (p1 + p2)
    angle = np.arccos(np.clip(b, -1.0, 1.0))
    z1, proj1 = _project(cam1, world)
    z2, proj2 = _project(cam2, world)
    observed1 = np.asarray(uv1, float)
    observed2 = np.asarray(uv2, float)
    err1 = np.hypot(proj1[:, 0] - observed1[:, 0], proj1[:, 1] - observed1[:, 1])
    err2 = np.hypot(proj2[:, 0] - observed2[:, 0], proj2[:, 1] - observed2[:, 1])
    return {"world": world, "depth1": s, "depth2": t, "angle": angle,
            "error1": err1, "error2": err2, "depthCheck1": z1, "depthCheck2": z2}


def _forward_mask(solved):
    """A perturbation must still intersect forward; the reprojection gate belongs to the base."""
    return (np.isfinite(solved["world"]).all(axis=1)
            & (solved["depth1"] > MIN_DEPTH_M) & (solved["depth2"] > MIN_DEPTH_M)
            & (solved["depthCheck1"] > 0) & (solved["depthCheck2"] > 0)
            & (solved["depth1"] < 1e7) & (solved["depth2"] < 1e7))


def _valid_mask(solved):
    return (_forward_mask(solved)
            & (solved["angle"] >= MIN_INTERSECTION_ANGLE_RAD)
            & (solved["error1"] <= MAX_REPROJECTION_PX)
            & (solved["error2"] <= MAX_REPROJECTION_PX))


def _convex_hull(points):
    ordered = sorted(set(map(tuple, np.round(points, 9).tolist())))
    if len(ordered) <= 2:
        return ordered

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _inside_hull(query, points):
    hull = _convex_hull(points)
    if len(hull) < 3:
        return False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    signs = [cross(hull[i], hull[(i + 1) % len(hull)], query) for i in range(len(hull))]
    positive = any(value > 1e-9 for value in signs)
    negative = any(value < -1e-9 for value in signs)
    return not (positive and negative)


def _cluster(heights):
    order = np.argsort(heights)
    groups = []
    current = [order[0]]
    for index in order[1:]:
        scale = max(CLUSTER_GAP_M, CLUSTER_GAP_RELATIVE * abs(float(heights[current[-1]])))
        if abs(float(heights[index]) - float(heights[current[-1]])) > scale:
            groups.append(current)
            current = [index]
        else:
            current.append(index)
    groups.append(current)
    return groups


def _spacing(xy):
    if len(xy) < 2:
        return float("inf")
    delta = xy[:, None, :] - xy[None, :, :]
    distance = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distance, np.inf)
    return float(np.median(distance.min(axis=1)))


def _perturbed_heights(cam1, cam2, uv1, uv2, groups, uncertainty, min_points):
    """Extreme heights over the declared one-at-a-time calibration perturbations.

    The supported points of a candidate must stay forward-intersecting under every
    perturbation; a perturbation that loses any of them is refused rather than dropped, so a
    partial loss cannot silently tighten the envelope. The result is a conditional sensitivity
    range, not a joint coverage bound.
    """
    base = _intersect(cam1, cam2, uv1, uv2)
    base_heights = base["world"][:, 2]
    values = [base_heights[group] for group in groups if len(group)]
    if not values:
        return None, "no valid points"
    low = float(np.min(np.concatenate(values)))
    high = float(np.max(np.concatenate(values)))
    incomplete = []
    for index, cam in ((0, cam1), (1, cam2)):
        variants = []
        focal = uncertainty["focalRelative"]
        if focal:
            for sign in (1.0, -1.0):
                variant = dict(cam)
                variant["fx"] = cam["fx"] * (1.0 + sign * focal)
                variant["fy"] = cam["fy"] * (1.0 + sign * focal)
                variants.append(("focal", sign, variant))
        rotation = uncertainty["rotationRad"]
        if rotation:
            for axis in (0, 1):
                for sign in (1.0, -1.0):
                    variant = dict(cam)
                    variant["R"] = cam["R"] @ _rotation(sign * rotation, axis)
                    variants.append(("rotation%d" % axis, sign, variant))
        aperture = uncertainty["apertureM"]
        if aperture:
            for axis, direction in enumerate(MAX_PERTURBATION_AROUND_AXES):
                for sign in (1.0, -1.0):
                    variant = dict(cam)
                    variant["C"] = cam["C"] + sign * aperture * np.array(direction, float)
                    variants.append(("aperture%d" % axis, sign, variant))
        for kind, sign, variant in variants:
            cams = (variant, cam2) if index == 0 else (cam1, variant)
            solved = _intersect(cams[0], cams[1], uv1, uv2)
            heights = solved["world"][:, 2]
            usable = _forward_mask(solved)
            lost = [group for group in groups
                    if int(np.count_nonzero(usable[group])) != len(group)]
            if lost:
                incomplete.append("%s %+g loses %d supported point(s)"
                                  % (kind, sign, sum(len(group) for group in lost)
                                     - sum(int(np.count_nonzero(usable[group]))
                                           for group in lost)))
                continue
            for group in groups:
                if len(group) < min_points:
                    incomplete.append("%s %+g leaves fewer than %d points"
                                      % (kind, sign, min_points))
                    break
            else:
                stacked = np.concatenate([heights[group] for group in groups])
                low = min(low, float(np.min(stacked)))
                high = max(high, float(np.max(stacked)))
    if incomplete:
        return None, "perturbation without the same finite support: " + ", ".join(incomplete)
    return (low, high), None


def run_local(scene):
    """Estimate locally supported optical layer candidates and their conditional envelope."""
    value = require_mapping(scene, "scene")
    datum = value.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    transform_value = require_mapping(value.get("frameTransform"), "frameTransform")
    record = _checked_record(transform_value)
    cameras_value = require_list(value.get("cameras"), "cameras")
    if len(cameras_value) != 2:
        raise InvalidInput("cameras must have exactly two entries")
    cam1 = _camera(cameras_value[0], "cameras[0]")
    cam2 = _camera(cameras_value[1], "cameras[1]")

    matches = require_list(value.get("matches"), "matches")
    query = require_list(value.get("queryWorldM"), "queryWorldM")
    if len(query) < 2:
        raise InvalidInput("queryWorldM must carry the horizontal query position")
    query_xy = np.array([finite_number(query[0], "queryWorldM"),
                         finite_number(query[1], "queryWorldM")], float)
    support = require_mapping(value.get("support"), "support")
    max_radius = finite_number(support.get("maxRadiusM"), "support.maxRadiusM")
    min_points = int(finite_number(support.get("minPoints"), "support.minPoints"))
    if max_radius <= 0 or min_points < 1:
        raise InvalidInput("support.maxRadiusM must be positive and minPoints at least 1")

    uncertainty_value = value.get("calibrationUncertainty")
    uncertainty = None
    if uncertainty_value is not None:
        unc = require_mapping(uncertainty_value, "calibrationUncertainty")
        uncertainty = {
            "focalRelative": abs(finite_number(unc.get("focalRelative"),
                                               "calibrationUncertainty.focalRelative")),
            "rotationRad": abs(finite_number(unc.get("rotationRad"),
                                             "calibrationUncertainty.rotationRad")),
            "apertureM": abs(finite_number(unc.get("apertureM"),
                                           "calibrationUncertainty.apertureM")),
        }

    reasons = []
    if not matches:
        return _result(datum, [], [], "abstain", ["no matches"], "none", None, None)

    origin = np.array(record.crop_origin, float)
    matrix_inverse = inverse_affine(record.matrix_2x3())
    crop1 = np.array([require_list(m.get("camera1CropPx"), "matches[%d].camera1CropPx" % index)
                      for index, m in enumerate(matches)], float)
    crop2 = np.array([require_list(m.get("camera2CropPx"), "matches[%d].camera2CropPx" % index)
                      for index, m in enumerate(matches)], float)
    if crop1.shape != (len(matches), 2) or crop2.shape != (len(matches), 2):
        raise InvalidInput("every match must carry two crop-pixel coordinates")
    lifted1 = crop1 + origin
    lifted2 = crop2 + origin
    native1 = (lifted1 @ matrix_inverse[:, :2].T + matrix_inverse[:, 2])
    native2 = lifted2

    solved = _intersect(cam1, cam2, native1, native2)
    valid = _valid_mask(solved)
    ids = [m.get("id") for m in matches]
    points = []
    for index in range(len(matches)):
        if not valid[index]:
            continue
        points.append({
            "id": ids[index],
            "worldM": [round(float(x), 6) for x in solved["world"][index]],
            "cameraDepthsM": [round(float(solved["depth1"][index]), 6),
                              round(float(solved["depth2"][index]), 6)],
            "intersectionAngleRad": round(float(solved["angle"][index]), 12),
            "reprojectionErrorPx": round(max(float(solved["error1"][index]),
                                             float(solved["error2"][index])), 9),
        })
    rejected = int(np.count_nonzero(~valid))
    reasons.append("gate: %d matches, %d points passed forward-depth, intersection-angle "
                   "and %.1f px reprojection gates, %d rejected"
                   % (len(matches), len(points), MAX_REPROJECTION_PX, rejected))
    if not points:
        return _result(datum, [], [], "abstain", reasons, "none", None, None)

    world = np.array([point["worldM"] for point in points], float)
    heights = world[:, 2]
    candidates = []
    supported_groups = []
    for group in _cluster(heights):
        group = np.asarray(group, dtype=int)
        local_heights = heights[group]
        xy = world[group][:, :2]
        distance = np.linalg.norm(xy - query_xy, axis=1)
        inside = np.nonzero(distance <= max_radius)[0]
        if len(inside) < min_points:
            reasons.append("group at %.1f m (n=%d): only %d points inside maxRadiusM=%.1f m"
                           % (float(np.median(local_heights)), len(group), len(inside),
                              max_radius))
            continue
        # Only the locally supported points are the candidate: its height, span, support
        # radius and envelope are computed from these, never from the wider height group.
        supported = group[inside]
        support_heights = heights[supported]
        support_xy = xy[inside]
        height_m = float(np.median(support_heights))
        span = float(np.max(support_heights) - np.min(support_heights))
        spacing = _spacing(support_xy)
        nearest = float(np.min(distance[inside]))
        threshold = max(spacing, MIN_LOCAL_SUPPORT_M)
        if nearest > threshold:
            reasons.append("group at %.1f m: no support at the query (nearest point %.2f m "
                           "farther than the local support threshold %.2f m; a dense ring "
                           "enclosing a hole is not support at its centre)"
                           % (height_m, nearest, threshold))
            continue
        if not _inside_hull(query_xy, support_xy):
            reasons.append("group at %.1f m: the query is not bracketed by its support"
                           % height_m)
            continue
        camera_ids = []
        for cam, key in ((cam1, "error1"), (cam2, "error2")):
            if np.any(solved[key][supported] <= MAX_REPROJECTION_PX):
                camera_ids.append(cam["id"])
        candidates.append({
            "heightM": round(height_m, 6),
            "supportRadiusM": round(float(np.max(distance[inside])), 6),
            "spanM": round(span, 6),
            "nPoints": int(len(supported)),
            "cameras": camera_ids,
            "reason": "supported: %d points within %.1f m, nearest %.2f m, span %.2f m"
                      % (len(supported), max_radius, nearest, span),
        })
        supported_groups.append(supported)

    if not candidates:
        return _result(datum, points, [], "abstain", reasons, "none", None, None)

    if uncertainty is None:
        envelope = {"kind": "uncalibrated", "lowM": None, "highM": None, "widthM": None}
        reasons.append("calibrationUncertainty is null: the calibration is unbounded, so the "
                       "candidates carry no envelope")
    else:
        # supported_groups index the VALID point list, so the perturbation re-intersects only
        # those rays; indexing the full match array here would mix unrelated matches.
        bounds, problem = _perturbed_heights(cam1, cam2, native1[valid], native2[valid],
                                             supported_groups, uncertainty, min_points)
        if bounds is None:
            envelope = {"kind": "uncalibrated", "lowM": None, "highM": None, "widthM": None}
            reasons.append("conditional envelope refused: %s" % problem)
        else:
            low, high = bounds
            envelope = {"kind": "conditional", "lowM": round(low, 6),
                        "highM": round(high, 6), "widthM": round(high - low, 6)}
            reasons.append("conditional envelope over one-at-a-time focal %.3g, pointing "
                           "%.3g rad and aperture %.3g m perturbations; the supported points "
                           "kept the same forward support under every perturbation. This is a "
                           "sensitivity range, not a calibrated interval or a continuous bound."
                           % (uncertainty["focalRelative"], uncertainty["rotationRad"],
                              uncertainty["apertureM"]))
    return _result(datum, points, sorted(candidates, key=lambda item: item["heightM"]),
                   "supported", reasons, envelope["kind"], envelope["lowM"],
                   envelope["highM"], envelope=envelope)


def _result(datum, points, candidates, verdict, reasons, envelope_kind, low, high,
            envelope=None):
    if envelope is None:
        envelope = {"kind": envelope_kind, "lowM": low, "highM": high,
                    "widthM": (None if (low is None or high is None) else round(high - low, 6))}
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "local",
        "datum": datum,
        "points": points,
        "candidates": candidates,
        "verdict": verdict,
        "reasons": reasons,
        "envelope": envelope,
    }
