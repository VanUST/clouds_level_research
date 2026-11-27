# PURPOSE: Stage 2 of the v2 archive benchmark: local optical layer heights from one stereo
#          pair, with the nominal estimate and the declared sensitivity perturbations kept
#          separate. A perturbation that loses a common match makes the envelope INCOMPLETE,
#          never narrower.
#
#          v2 rules (CONTRACT.md#v2-decisions, local height):
#          - Crop pixels are restored to the native cameras through the recorded transform;
#            camera 1's lifted point is stored in camera 2's frame and its affine is inverted
#            once. Rays use the OpenCV fisheye model (no pinhole disparity off-axis).
#          - Points keep the actual match identities; rejected correspondences do not survive
#            as 3D points.
#          - Spatially distinct triangulated samples are clustered locally; a candidate is
#            built from its locally supported samples only. A support radius that describes
#            the contributing samples is reported as a sample radius, never as a filled patch.
#          - Each declared perturbation (id, focalRelative, rotationRad, apertureM, complete)
#            is re-applied to both cameras one component at a time at both signs, all gates
#            and local support are reapplied on the common distinct match identities, and the
#            perturbation is exposed with its own height/width/complete. A lost solution
#            marks the envelope incomplete.
#          - The output keeps the nominal estimate and the sensitivity list separately; the
#            envelope is a conditional sensitivity range, not a calibrated interval.
# INPUTS: {schemaVersion:2, datum, frameTransform, cameras[2], matches[], queryWorldM,
#         support, calibrationUncertainty, perturbations[]}.
# OUTPUTS: {schemaVersion:2, stage:"local", datum, points, estimateM, candidates, verdict,
#          reasons, envelope{kind,lowM,highM,widthM,incomplete}, sensitivity[]}.
# KEYWORDS: local_height, v2, perturbations, incomplete_envelope, fisheye, support
from __future__ import annotations

import math

import cv2
import numpy as np

from cbh.conventions import MATRIX_DIRECTION, inverse_affine
from cbh.data.mask import MASK_VERSION
from cbh.data.transform import TRANSFORM_VERSION, FrameTransform

from ._common import InvalidInput, finite_number, require_list, require_mapping, triple

SCHEMA_VERSION = 2
MIN_INTERSECTION_ANGLE_RAD = 1e-4
MAX_REPROJECTION_PX = 2.0
MIN_DEPTH_M = 1e-3
CLUSTER_GAP_M = 25.0
CLUSTER_GAP_RELATIVE = 0.01
MIN_LOCAL_SUPPORT_M = 5.0
ACCEPTED_DIRECTIONS = (MATRIX_DIRECTION, "camera1")
ACCEPTED_MASKS = (MASK_VERSION, "cbh.mask/1")


def _checked_record(payload):
    try:
        record = FrameTransform.from_json(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidInput("frameTransform is missing a field this consumer reads: %s" % exc)
    if record.version != TRANSFORM_VERSION:
        raise InvalidInput("frame transform version %r is not the version read (%r)"
                           % (record.version, TRANSFORM_VERSION))
    if record.matrix_direction not in ACCEPTED_DIRECTIONS:
        raise InvalidInput("frame transform matrix direction %r is not one of %s"
                           % (record.matrix_direction, ACCEPTED_DIRECTIONS))
    if record.mask_version not in ACCEPTED_MASKS:
        raise InvalidInput("frame transform mask version %r is not one read (%s)"
                           % (record.mask_version, ACCEPTED_MASKS))
    return record


def _rotation(angle, axis):
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def _camera(value, what):
    cam = require_mapping(value, what)
    rotation = require_list(cam.get("worldToCameraRotation"), what + ".worldToCameraRotation")
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise InvalidInput(what + ".worldToCameraRotation must be 3x3")
    R = np.array([[finite_number(x, what + ".worldToCameraRotation") for x in row]
                  for row in rotation], float)
    aperture = triple(cam.get("apertureM"), what + ".apertureM")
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
        raise InvalidInput(what + ".fisheyeCoeffs must have four coefficients")
    k = np.array([finite_number(x, what + ".fisheyeCoeffs") for x in coeffs], float)
    mask_radius = finite_number(cam.get("maskRadiusPx"), what + ".maskRadiusPx")
    return {"id": cam.get("id"), "R": R, "C": np.array(aperture, float),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "k": k, "maskRadiusPx": mask_radius}


def _intrinsics(cam):
    return (np.array([[cam["fx"], 0.0, cam["cx"]], [0.0, cam["fy"], cam["cy"]],
                      [0.0, 0.0, 1.0]], float), cam["k"].reshape(4, 1))


def _rays(cam, uv):
    K, D = _intrinsics(cam)
    normalized = cv2.fisheye.undistortPoints(
        np.asarray(uv, float).reshape(-1, 1, 2), K, D, None, None).reshape(-1, 2)
    rays = np.concatenate([normalized, np.ones((len(normalized), 1))], axis=1)
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return cam["C"].reshape(1, 3), rays @ cam["R"]


def _project(cam, world):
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
    return z, np.stack([np.where(z > 0, u, np.nan), np.where(z > 0, v, np.nan)], axis=1)


def _intersect(cam1, cam2, uv1, uv2):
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
    world = 0.5 * ((C1 + s[:, None] * d1) + (C2 + t[:, None] * d2))
    angle = np.arccos(np.clip(b, -1.0, 1.0))
    z1, proj1 = _project(cam1, world)
    z2, proj2 = _project(cam2, world)
    observed1 = np.asarray(uv1, float)
    observed2 = np.asarray(uv2, float)
    err1 = np.hypot(proj1[:, 0] - observed1[:, 0], proj1[:, 1] - observed1[:, 1])
    err2 = np.hypot(proj2[:, 0] - observed2[:, 0], proj2[:, 1] - observed2[:, 1])
    return {"world": world, "depth1": s, "depth2": t, "angle": angle,
            "error1": err1, "error2": err2, "z1": z1, "z2": z2}


def _forward(solved):
    return (np.isfinite(solved["world"]).all(axis=1)
            & (solved["depth1"] > MIN_DEPTH_M) & (solved["depth2"] > MIN_DEPTH_M)
            & (solved["z1"] > 0) & (solved["z2"] > 0)
            & (solved["depth1"] < 1e7) & (solved["depth2"] < 1e7))


def _valid(solved):
    return (_forward(solved)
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
    return not (any(value > 1e-9 for value in signs)
                and any(value < -1e-9 for value in signs))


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


def _local_candidates(world, query_xy, max_radius, min_points, valid_ids, solved):
    candidates = []
    for group in _cluster(world[:, 2]):
        group = np.asarray(group, dtype=int)
        xy = world[group][:, :2]
        distance = np.linalg.norm(xy - query_xy, axis=1)
        inside = np.nonzero(distance <= max_radius)[0]
        if len(inside) < min_points:
            continue
        supported = group[inside]
        heights = world[supported, 2]
        support_xy = xy[inside]
        nearest = float(np.min(distance[inside]))
        threshold = max(_spacing(support_xy), MIN_LOCAL_SUPPORT_M)
        if nearest > threshold:
            continue
        if not _inside_hull(query_xy, support_xy):
            continue
        ids = [valid_ids[index] for index in supported]
        cameras = [cam for cam, key in (("c1", "error1"), ("c2", "error2"))
                   if np.any(solved[key][supported] <= MAX_REPROJECTION_PX)]
        candidates.append({
            "heightM": round(float(np.median(heights)), 6),
            "supportRadiusM": round(float(np.max(distance[inside])), 6),
            "spanM": round(float(np.max(heights) - np.min(heights)), 6),
            "nPoints": int(len(supported)),
            "cameras": cameras,
            "ids": ids,
            "reason": "locally supported: %d samples within %.1f m, nearest %.2f m"
                      % (len(supported), max_radius, nearest),
        })
    candidates.sort(key=lambda item: item["heightM"])
    return candidates


def _perturbation_variants(cam1, cam2, perturbation):
    """One-at-a-time +/- variants of the declared coherent calibration perturbation."""
    focal = float(perturbation["focalRelative"])
    rotation = float(perturbation["rotationRad"])
    aperture = float(perturbation["apertureM"])
    variants = []
    if focal:
        for sign in (1.0, -1.0):
            pair = []
            for cam in (cam1, cam2):
                variant = dict(cam)
                variant["fx"] = cam["fx"] * (1.0 + sign * focal)
                variant["fy"] = cam["fy"] * (1.0 + sign * focal)
                pair.append(variant)
            variants.append(("focal%+g" % sign, pair[0], pair[1]))
    if rotation:
        for axis in (0, 1):
            for sign in (1.0, -1.0):
                pair = []
                for cam in (cam1, cam2):
                    variant = dict(cam)
                    variant["R"] = cam["R"] @ _rotation(sign * rotation, axis)
                    pair.append(variant)
                variants.append(("rotation%d%+g" % (axis, sign), pair[0], pair[1]))
    if aperture:
        for axis in range(3):
            direction = np.zeros(3)
            direction[axis] = 1.0
            for sign in (1.0, -1.0):
                pair = []
                for cam in (cam1, cam2):
                    variant = dict(cam)
                    variant["C"] = cam["C"] + sign * aperture * direction
                    pair.append(variant)
                variants.append(("aperture%d%+g" % (axis, sign), pair[0], pair[1]))
    return variants


def _sensitivity(cam1, cam2, native1, native2, common_ids, nominal_ids, perturbation):
    """One perturbation's height/width/complete on the common match identities."""
    variants = _perturbation_variants(cam1, cam2, perturbation)
    if not variants:
        return {"id": perturbation["id"], "heightM": None, "lowM": None, "highM": None,
                "widthM": 0.0, "complete": bool(perturbation["declaredComplete"]),
                "nPoints": len(common_ids), "reason": "no non-zero component"}
    heights = []
    incomplete = False
    reasons = []
    for label, variant1, variant2 in variants:
        solved = _intersect(variant1, variant2, native1, native2)
        valid = _valid(solved)
        lost = [index for index in common_ids if not valid[index]]
        if lost:
            incomplete = True
            reasons.append("%s loses %d common match(es)" % (label, len(lost)))
            continue
        heights.append(solved["world"][nominal_ids, 2])
    flat = np.concatenate(heights) if heights else np.zeros(0)
    if len(flat) == 0:
        return {"id": perturbation["id"], "heightM": None, "lowM": None, "highM": None,
                "widthM": None, "complete": False, "nPoints": 0,
                "reason": "; ".join(reasons) or "no valid solution"}
    low, high = float(np.min(flat)), float(np.max(flat))
    complete = not incomplete and bool(perturbation["declaredComplete"])
    if not perturbation["declaredComplete"]:
        reasons.append("the perturbation is declared incomplete")
    return {"id": perturbation["id"], "heightM": round(float(np.median(flat)), 6),
            "lowM": round(low, 6), "highM": round(high, 6), "widthM": round(high - low, 6),
            "complete": complete, "nPoints": int(len(flat)),
            "reason": "; ".join(reasons) if reasons else None}


def run_local(scene):
    """Estimate local layer candidates with a separate nominal estimate and sensitivity."""
    value = require_mapping(scene, "scene")
    if value.get("schemaVersion") != SCHEMA_VERSION:
        raise InvalidInput("local scene schemaVersion must be %d" % SCHEMA_VERSION)
    datum = value.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    record = _checked_record(require_mapping(value.get("frameTransform"), "frameTransform"))
    cameras_value = require_list(value.get("cameras"), "cameras")
    if len(cameras_value) != 2:
        raise InvalidInput("cameras must have exactly two entries")
    cam1 = _camera(cameras_value[0], "cameras[0]")
    cam2 = _camera(cameras_value[1], "cameras[1]")
    matches = require_list(value.get("matches"), "matches")
    if not matches:
        raise InvalidInput("matches must not be empty")
    query = require_list(value.get("queryWorldM"), "queryWorldM")
    query_xy = np.array([finite_number(query[0], "queryWorldM"),
                         finite_number(query[1], "queryWorldM")], float)
    support = require_mapping(value.get("support"), "support")
    max_radius = finite_number(support.get("maxRadiusM"), "support.maxRadiusM")
    min_points = int(finite_number(support.get("minPoints"), "support.minPoints"))
    if max_radius <= 0 or min_points < 1:
        raise InvalidInput("support.maxRadiusM must be positive and minPoints >= 1")
    perturbations = []
    for index, item in enumerate(require_list(value.get("perturbations"),
                                               "perturbations")):
        perturbation = require_mapping(item, "perturbations[%d]" % index)
        identifier = perturbation.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise InvalidInput("perturbations[%d].id must be a non-empty string" % index)
        perturbations.append({
            "id": identifier,
            "focalRelative": abs(finite_number(perturbation.get("focalRelative"),
                                               "perturbations[%d].focalRelative" % index)),
            "rotationRad": abs(finite_number(perturbation.get("rotationRad"),
                                             "perturbations[%d].rotationRad" % index)),
            "apertureM": abs(finite_number(perturbation.get("apertureM"),
                                           "perturbations[%d].apertureM" % index)),
            "declaredComplete": bool(perturbation.get("complete", True)),
        })

    origin = np.array(record.crop_origin, float)
    matrix_inverse = inverse_affine(record.matrix_2x3())
    crop1 = np.array([require_list(m.get("camera1CropPx"),
                                   "matches[%d].camera1CropPx" % index)
                      for index, m in enumerate(matches)], float)
    crop2 = np.array([require_list(m.get("camera2CropPx"),
                                   "matches[%d].camera2CropPx" % index)
                      for index, m in enumerate(matches)], float)
    native1 = (crop1 + origin) @ matrix_inverse[:, :2].T + matrix_inverse[:, 2]
    native2 = crop2 + origin
    ids = [m.get("id") for m in matches]
    if len(set(ids)) != len(ids) or any(not isinstance(identifier, str) for identifier in ids):
        raise InvalidInput("match ids must be unique non-empty strings")

    solved = _intersect(cam1, cam2, native1, native2)
    valid = _valid(solved)
    valid_indices = [index for index in range(len(matches)) if valid[index]]
    if not valid_indices:
        return {"schemaVersion": SCHEMA_VERSION, "stage": "local", "datum": datum,
                "points": [], "estimateM": None, "candidates": [], "verdict": "abstain",
                "reasons": ["no match passed the forward-depth, intersection-angle and "
                            "reprojection gates"],
                "envelope": {"kind": "none", "lowM": None, "highM": None, "widthM": None,
                             "incomplete": False},
                "sensitivity": []}
    world = solved["world"][valid]
    points = [{"id": ids[index],
               "worldM": [round(float(x), 6) for x in solved["world"][index]],
               "cameraDepthsM": [round(float(solved["depth1"][index]), 6),
                                 round(float(solved["depth2"][index]), 6)],
               "intersectionAngleRad": round(float(solved["angle"][index]), 12),
               "reprojectionErrorPx": round(max(float(solved["error1"][index]),
                                                float(solved["error2"][index])), 9)}
              for index in valid_indices]
    candidates = _local_candidates(world, query_xy, max_radius, min_points,
                                   [ids[index] for index in valid_indices], solved)
    estimate = None
    nominal_ids = []
    if candidates:
        dominant = max(candidates, key=lambda item: item["nPoints"])
        estimate = dominant["heightM"]
        # the dominant candidate's sample ids are full-match indices
        by_id = {ids[index]: index for index in valid_indices}
        nominal_ids = [by_id[identifier] for identifier in dominant["ids"]]
    sensitivity = []
    complete_all = True
    lows = []
    highs = []
    common_ids = valid_indices
    for perturbation in perturbations:
        entry = _sensitivity(cam1, cam2, native1, native2, common_ids, nominal_ids,
                             perturbation)
        sensitivity.append(entry)
        if not entry["complete"]:
            complete_all = False
        if entry["lowM"] is not None and entry["highM"] is not None:
            lows.append(entry["lowM"])
            highs.append(entry["highM"])
    if lows and highs:
        low, high = min(lows), max(highs)
        envelope = {"kind": "conditional", "lowM": round(low, 6), "highM": round(high, 6),
                    "widthM": round(high - low, 6), "incomplete": not complete_all}
    else:
        envelope = {"kind": "none", "lowM": None, "highM": None, "widthM": None,
                    "incomplete": not complete_all}
    clean = [{key: value for key, value in candidate.items() if key != "ids"}
             for candidate in candidates]
    reasons = []
    if not candidates:
        reasons.append("no locally supported candidate at the query")
    if not complete_all:
        reasons.append("at least one declared perturbation lost a common match; the "
                       "envelope is incomplete, not narrower")
    return {"schemaVersion": SCHEMA_VERSION, "stage": "local", "datum": datum,
            "points": points, "estimateM": estimate, "candidates": clean,
            "verdict": "supported" if candidates else "abstain",
            "reasons": reasons, "envelope": envelope, "sensitivity": sensitivity}
