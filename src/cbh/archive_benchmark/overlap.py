# PURPOSE: Stage 3 of the v2 archive benchmark: decide whether the finite DOL-2 footprint
#          meets the SAME observed patch in two explicit camera masks over declared height,
#          pose and acquisition-window hypotheses. The geometric verdict is tabulated even
#          when timing is unknown; the acquisition-gated verdict is then indeterminate. The
#          stage never verifies a shared base.
#
#          v2 rules (CONTRACT.md#v2-decisions, local height and direct overlap):
#          - Exactly two explicit camera records with stable ids, fisheye intrinsics, pose
#            and a declared usable mask radius about the principal point. One view is invalid.
#          - Each hypothesis declares {id,heightM,apertureM,direction,halfAngleRad,windowsS}.
#            The footprint is the cone section at the declared height: centre on the axis,
#            semi-minor = tan(halfAngle)*slant, semi-major = that / cos(tilt); a slant times
#            tangent alone is not the section of a tilted cone at a horizontal plane.
#          - A patch {id,centerWorldM,radiusM,state,views} is one measured disc; views lists
#            the cameras that observed THAT disc. Support needs one patch with both views,
#            visible in both masks, meeting the finite footprint. Disjoint same-surface
#            patches are not a filled disc. Exclusion needs an observed_empty patch that
#            covers the ENTIRE footprint in both views with no conflicting support.
#          - windowsS maps c1, c2 and beam to [startS,endS]; all three must share a strictly
#            positive common interval. Missing windows leave the geometry tabulated and gate
#            the acquisition verdict to indeterminate; a touching boundary is not a window.
#          - All hypotheses must support one consistent patch/surface for a robust proposal.
#            verified is always false in this stage.
# INPUTS: {schemaVersion:2, datum, cameras[2], beam, hypotheses[], surfaces[]}.
# OUTPUTS: {schemaVersion:2, stage:"overlap", datum, geometricVerdict, verdict, verified,
#          hypotheses[], reasons[]}.
# KEYWORDS: overlap, v2, finite_footprint, cone_section, masks, windows, observed_empty
from __future__ import annotations

import math

import numpy as np

from ._common import InvalidInput, finite_number, require_list, require_mapping, triple

SCHEMA_VERSION = 2
PATCH_STATES = ("support", "observed_empty")


def _camera(value, what):
    cam = require_mapping(value, what)
    identifier = cam.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise InvalidInput(what + ".id must be a non-empty string")
    rotation = require_list(cam.get("worldToCameraRotation"), what + ".worldToCameraRotation")
    if len(rotation) != 3 or any(len(row) != 3 for row in rotation):
        raise InvalidInput(what + ".worldToCameraRotation must be 3x3")
    R = np.array([[finite_number(x, what) for x in row] for row in rotation], float)
    aperture = np.array(triple(cam.get("apertureM"), what + ".apertureM"), float)
    focal = require_list(cam.get("focalScalesPx"), what + ".focalScalesPx")
    if len(focal) != 2:
        raise InvalidInput(what + ".focalScalesPx must have two scales")
    fx, fy = (finite_number(x, what + ".focalScalesPx") for x in focal)
    centre = require_list(cam.get("principalPointPx"), what + ".principalPointPx")
    if len(centre) != 2:
        raise InvalidInput(what + ".principalPointPx must have two components")
    cx, cy = (finite_number(x, what + ".principalPointPx") for x in centre)
    coeffs = require_list(cam.get("fisheyeCoeffs"), what + ".fisheyeCoeffs")
    if len(coeffs) != 4:
        raise InvalidInput(what + ".fisheyeCoeffs must have four coefficients")
    k = np.array([finite_number(x, what + ".fisheyeCoeffs") for x in coeffs], float)
    mask_radius = finite_number(cam.get("maskRadiusPx"), what + ".maskRadiusPx")
    return {"id": identifier, "R": R, "C": aperture, "fx": fx, "fy": fy,
            "cx": cx, "cy": cy, "k": k, "maskRadiusPx": mask_radius}


def _project(cam, world):
    delta = np.asarray(world, float).reshape(-1, 3) - cam["C"].reshape(1, 3)
    x_cam = delta @ cam["R"].T
    x, y, z = x_cam[:, 0], x_cam[:, 1], x_cam[:, 2]
    theta = np.arctan2(np.hypot(x, y), z)
    theta2 = theta * theta
    k1, k2, k3, k4 = cam["k"]
    theta_d = theta * (1.0 + k1 * theta2 + k2 * theta2 ** 2 + k3 * theta2 ** 3
                       + k4 * theta2 ** 4)
    phi = np.arctan2(y, x)
    u = cam["cx"] + cam["fx"] * theta_d * np.cos(phi)
    v = cam["cy"] + cam["fy"] * theta_d * np.sin(phi)
    return np.stack([u, v], axis=1), z


def _visible(cam, point):
    pixels, depth = _project(cam, point)
    if depth[0] <= 0:
        return False
    return float(math.hypot(pixels[0][0] - cam["cx"], pixels[0][1] - cam["cy"])) \
        <= cam["maskRadiusPx"]


def _unit_direction(value, what):
    direction = np.array(triple(value, what), float)
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 0:
        raise InvalidInput(what + " must be a non-zero vector")
    if direction[2] <= 0:
        raise InvalidInput(what + " must point upwards (direction[2] > 0)")
    return direction / norm


def _patches(surfaces, what):
    records = []
    for index, value in enumerate(require_list(surfaces, what)):
        surface = require_mapping(value, what + "[%d]" % index)
        surface_id = surface.get("id")
        if not isinstance(surface_id, str) or not surface_id:
            raise InvalidInput(what + "[%d].id must be a non-empty string" % index)
        height = finite_number(surface.get("heightM"), what + "[%d].heightM" % index)
        for patch_index, patch_value in enumerate(require_list(surface.get("patches"),
                                                               what + "[%d].patches" % index)):
            patch = require_mapping(patch_value, what + "[%d].patches[%d]"
                                    % (index, patch_index))
            patch_id = patch.get("id")
            if not isinstance(patch_id, str) or not patch_id:
                raise InvalidInput("patch id must be a non-empty string")
            state = patch.get("state")
            if state not in PATCH_STATES:
                raise InvalidInput("patch %s state must be support/observed_empty" % patch_id)
            views = require_list(patch.get("views", []), "patch %s views" % patch_id)
            if any(view not in ("c1", "c2") for view in views):
                raise InvalidInput("patch %s views must list c1/c2" % patch_id)
            records.append({"id": patch_id, "surfaceId": surface_id, "surfaceHeightM": height,
                            "centre": np.array(triple(patch.get("centerWorldM"),
                                                      "patch %s centerWorldM" % patch_id),
                                               float),
                            "radius": finite_number(patch.get("radiusM"),
                                                    "patch %s radiusM" % patch_id),
                            "state": state, "views": list(views)})
    return records


def _window(value, what):
    if value is None:
        return None
    interval = require_list(value, what)
    if len(interval) != 2:
        raise InvalidInput(what + " must have two bounds")
    start = finite_number(interval[0], what)
    end = finite_number(interval[1], what)
    if end < start:
        raise InvalidInput(what + " end precedes start")
    return (start, end)


def _hypotheses(items, beam):
    hypotheses = []
    for index, item in enumerate(require_list(items, "hypotheses")):
        hypothesis = require_mapping(item, "hypotheses[%d]" % index)
        identifier = hypothesis.get("id")
        if not isinstance(identifier, str) or not identifier:
            raise InvalidInput("hypotheses[%d].id must be a non-empty string" % index)
        height = finite_number(hypothesis.get("heightM"), "hypotheses[%d].heightM" % index)
        aperture = np.array(triple(hypothesis.get("apertureM", beam["apertureM"]),
                                   "hypotheses[%d].apertureM" % index), float)
        direction = _unit_direction(hypothesis.get("direction", beam["direction"]),
                                    "hypotheses[%d].direction" % index)
        half_angle = finite_number(hypothesis.get("halfAngleRad", beam["halfAngleRad"]),
                                   "hypotheses[%d].halfAngleRad" % index)
        if half_angle < 0:
            raise InvalidInput("hypotheses[%d].halfAngleRad must not be negative" % index)
        windows_value = hypothesis.get("windowsS")
        windows = None
        if windows_value is not None:
            windows_map = require_mapping(windows_value, "hypotheses[%d].windowsS" % index)
            windows = {name: _window(windows_map.get(name),
                                     "hypotheses[%d].windowsS.%s" % (index, name))
                       for name in ("c1", "c2", "beam")}
        hypotheses.append({"id": identifier, "heightM": height, "aperture": aperture,
                           "direction": direction, "halfAngleRad": half_angle,
                           "windows": windows})
    return hypotheses


def _common_window(windows, camera_ids):
    if windows is None:
        return None, "unknown"
    intervals = [windows[name] for name in camera_ids] + [windows["beam"]]
    if any(interval is None for interval in intervals):
        return None, "unknown"
    start = max(interval[0] for interval in intervals)
    end = min(interval[1] for interval in intervals)
    if end - start > 0:
        return {"startS": start, "endS": end}, "overlap"
    if end - start == 0 and start == end:
        return None, "touching"
    return None, "disjoint"


def _footprint(hypothesis):
    """/tuple(centre, footprintRadiusM, slant)/."""
    direction = hypothesis["direction"]
    dz = float(direction[2])
    t = (hypothesis["heightM"] - float(hypothesis["aperture"][2])) / dz
    if t <= 0:
        return None
    centre = hypothesis["aperture"] + t * direction
    slant = math.tan(hypothesis["halfAngleRad"]) * t
    # the cone section at the horizontal plane: semi-major = slant / cos(tilt)
    return centre, slant / dz, slant


def _assess(hypothesis, cameras, patches):
    footprint = _footprint(hypothesis)
    if footprint is None:
        return {"geometry": "indeterminate", "reason": "the height is behind the aperture",
                "hypothesis": None}
    centre, footprint_radius, _slant = footprint
    view_rows = {}
    shared_support = []
    shared_empty = []
    for camera in cameras:
        support_patches = []
        empty_patches = []
        visible = _visible(camera, centre)
        for patch in patches:
            if camera["id"] not in patch["views"]:
                continue
            patch_visible = _visible(camera, patch["centre"])
            if not patch_visible:
                continue
            distance = float(np.linalg.norm(patch["centre"] - centre))
            if patch["state"] == "support" and distance <= patch["radius"] + footprint_radius:
                support_patches.append(patch)
            if patch["state"] == "observed_empty" \
                    and distance + footprint_radius <= patch["radius"]:
                empty_patches.append(patch)
        view_rows[camera["id"]] = {
            "support": bool(support_patches),
            "exclusion": bool(empty_patches),
            "visibility": visible,
            "patchIds": sorted({patch["id"] for patch in support_patches}
                               | {patch["id"] for patch in empty_patches}),
        }
        shared_support.append({patch["id"] for patch in support_patches
                               if all(other in patch["views"] for other in
                                      [cam["id"] for cam in cameras])})
        shared_empty.append({patch["id"] for patch in empty_patches
                             if all(other in patch["views"] for other in
                                    [cam["id"] for cam in cameras])})
    shared_support_ids = set.intersection(*shared_support) if shared_support else set()
    shared_empty_ids = set.intersection(*shared_empty) if shared_empty else set()
    if shared_support_ids:
        geometry = "hit"
        reason = "the finite footprint meets the same observed disc in both masks"
    elif shared_empty_ids:
        geometry = "miss"
        reason = "the observed-empty disc covers the entire footprint in both masks"
    elif all(view_rows[cam["id"]]["support"] for cam in cameras):
        geometry = "indeterminate"
        reason = "support is on disjoint discs, not one observed disc in both views"
    elif any(view_rows[cam["id"]]["exclusion"] for cam in cameras):
        geometry = "indeterminate"
        reason = "a partial observed-empty patch does not cover the whole footprint"
    else:
        geometry = "indeterminate"
        reason = "the footprint is not observed by both cameras"
    return {"geometry": geometry, "reason": reason,
            "footprintRadiusM": round(footprint_radius, 6),
            "centre": [round(float(value), 6) for value in centre],
            "views": view_rows,
            "sharedSupport": sorted(shared_support_ids),
            "sharedEmpty": sorted(shared_empty_ids)}


def run_overlap(scene):
    """Finite two-view footprint over declared hypotheses; never verifies a shared base."""
    value = require_mapping(scene, "scene")
    if value.get("schemaVersion") != SCHEMA_VERSION:
        raise InvalidInput("overlap scene schemaVersion must be %d" % SCHEMA_VERSION)
    datum = value.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    cameras_value = require_list(value.get("cameras"), "cameras")
    if len(cameras_value) != 2:
        raise InvalidInput("overlap requires exactly two explicit camera records")
    cameras = [_camera(cameras_value[0], "cameras[0]"),
               _camera(cameras_value[1], "cameras[1]")]
    if cameras[0]["id"] == cameras[1]["id"]:
        raise InvalidInput("the two camera records need distinct ids")
    beam_value = require_mapping(value.get("beam"), "beam")
    beam_id = beam_value.get("id")
    if not isinstance(beam_id, str) or not beam_id:
        raise InvalidInput("beam.id must be a non-empty string")
    beam = {"id": beam_id,
            "apertureM": triple(beam_value.get("apertureM"), "beam.apertureM"),
            "direction": triple(beam_value.get("direction"), "beam.direction"),
            "halfAngleRad": finite_number(beam_value.get("halfAngleRad"),
                                          "beam.halfAngleRad")}
    hypotheses = _hypotheses(value.get("hypotheses"), beam)
    if not hypotheses:
        raise InvalidInput("at least one hypothesis is required")
    patches = _patches(value.get("surfaces", []), "surfaces")

    results = []
    for hypothesis in hypotheses:
        assessment = _assess(hypothesis, cameras, patches)
        window, window_state = _common_window(hypothesis["windows"],
                                              [cam["id"] for cam in cameras])
        assessment.update({"id": hypothesis["id"], "heightM": hypothesis["heightM"],
                           "window": window, "windowState": window_state})
        results.append(assessment)

    geometries = [item["geometry"] for item in results]
    if all(geometry == "hit" for geometry in geometries):
        geometric = "hit"
    elif all(geometry == "miss" for geometry in geometries):
        geometric = "miss"
    else:
        geometric = "indeterminate"
    if geometric == "hit":
        consistent = set.intersection(*[set(item["sharedSupport"]) for item in results])
        if not consistent:
            geometric = "indeterminate"
    if geometric == "miss":
        consistent = set.intersection(*[set(item["sharedEmpty"]) for item in results])
        if not consistent:
            geometric = "indeterminate"

    acquisition_ok = all(item["windowState"] == "overlap" for item in results)
    if geometric in ("hit", "miss") and acquisition_ok:
        verdict = geometric
    else:
        verdict = "indeterminate"

    reasons = []
    if geometric == "hit":
        reasons.append("geometric hit: one observed disc supports the finite footprint in "
                       "both masks under every hypothesis")
    elif geometric == "miss":
        reasons.append("geometric miss: observed-empty discs cover the whole footprint in "
                       "both masks under every hypothesis")
    else:
        reasons.append("geometric verdict is indeterminate")
    if not acquisition_ok:
        reasons.append("acquisition windows are unknown, touching or disjoint; the "
                       "acquisition-gated verdict is indeterminate")
    reasons.append("verified is always false in the overlap stage")
    output = []
    for item in results:
        output.append({
            "id": item["id"], "heightM": item["heightM"],
            "footprintRadiusM": item["footprintRadiusM"],
            "footprintCenterM": item["centre"],
            "window": item["window"], "windowState": item["windowState"],
            "views": {camera["id"]: item["views"][camera["id"]] for camera in cameras},
            "sharedSupport": item["sharedSupport"],
            "sharedEmpty": item["sharedEmpty"],
            "reason": item["reason"]})
    return {"schemaVersion": SCHEMA_VERSION, "stage": "overlap", "datum": datum,
            "geometricVerdict": geometric, "verdict": verdict, "verified": False,
            "hypotheses": output, "reasons": reasons}
