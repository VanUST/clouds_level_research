# PURPOSE: Stage 3 of the archive benchmark: decide whether the projected DOL-2 beam could
#          observe the same cloud surface as the stereopair, over a DECLARED set of height,
#          pose and clock hypotheses, BEFORE any height comparison is allowed.
#
#          The beam is a finite footprint: at height hypothesis h the footprint centre is the
#          point where the (posed) beam axis crosses the horizontal plane z = h and its radius
#          is tan(halfAngle) x slant distance. A surface patch is finite support seen by one
#          camera (a ball around centerWorldM with radiusM). A hypothesis HITS when, for every
#          declared pose perturbation, the footprint meets a patch seen by camera 1 AND a patch
#          seen by camera 2. MISS requires the exclusion to be supported over the entire
#          declared hypothesis set. A hole enclosed by patches, support in only one camera, an
#          unbounded height set, an unknown clock or an unresolved return identity is
#          INDETERMINATE, never a miss.
#
#          The verified flag is always false here: a geometric overlap is observability, not a
#          detection of a shared base, and verification needs independently labeled keys (the
#          evaluation stage). The function never reads reference heights and has no reference
#          argument.
# INPUTS: {datum, beam, heightHypothesesM[], posePerturbationsRad[], surfaces[], queryWorldM}.
# OUTPUTS: {schemaVersion, stage, datum, verdict, verified, hypotheses[], reasons[]}.
# KEYWORDS: overlap, dol2_beam, footprint, patch_support, hypotheses, indeterminate, nominal
from __future__ import annotations

import math

import numpy as np

from ._common import (InvalidInput, finite_number, number_or_null, require_list,
                      require_mapping, triple)

SCHEMA_VERSION = 1
SOURCE_VALUES = ("surveyed", "nominal", "map")
RETURN_VALUES = ("resolved", "unresolved")
PATCH_STATES = ("support", "no_return")


def _rotation(angles):
    rx, ry, rz = angles
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], float)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], float)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], float)
    return Rz @ Ry @ Rx


def _patch(value, what):
    patch = require_mapping(value, what)
    camera = patch.get("camera")
    if not isinstance(camera, str) or not camera:
        raise InvalidInput(what + ".camera must be a camera id")
    centre = np.array(triple(patch.get("centerWorldM"), what + ".centerWorldM"), float)
    radius = finite_number(patch.get("radiusM"), what + ".radiusM")
    if radius < 0:
        raise InvalidInput(what + ".radiusM must not be negative")
    state = patch.get("state", "support")
    if state not in PATCH_STATES:
        raise InvalidInput("%s.state must be one of %s" % (what, PATCH_STATES))
    return {"camera": camera, "centre": centre, "radius": radius, "state": state}


def _surface(value, what):
    surface = require_mapping(value, what)
    identifier = surface.get("id")
    if not isinstance(identifier, str) or not identifier:
        raise InvalidInput(what + ".id must be a non-empty string")
    height = finite_number(surface.get("heightM"), what + ".heightM")
    patches = [_patch(item, "%s.patches[%d]" % (what, index))
               for index, item in enumerate(require_list(surface.get("patches"),
                                                         what + ".patches"))]
    for patch in patches:
        patch["surfaceId"] = identifier
        patch["surfaceHeightM"] = height
    return {"id": identifier, "heightM": height, "patches": patches}


def _footprint(aperture, direction, half_angle, height):
    """The beam footprint at one height: ((centre, radius), None) or (None, refusal)."""
    if abs(direction[2]) < 1e-12:
        return None, "beam axis does not reach a horizontal plane"
    t = (height - aperture[2]) / direction[2]
    if t <= 0:
        return None, "height hypothesis is behind the beam aperture"
    centre = aperture + t * direction
    radius = math.tan(half_angle) * t
    return (centre, radius), None


def run_overlap(scene):
    """Direct-overlap verdict over the declared hypotheses. Pure, deterministic."""
    value = require_mapping(scene, "scene")
    datum = value.get("datum")
    if not isinstance(datum, str) or not datum:
        raise InvalidInput("datum must be a non-empty string")
    beam = require_mapping(value.get("beam"), "beam")
    aperture = np.array(triple(beam.get("apertureM"), "beam.apertureM"), float)
    half_angle = finite_number(beam.get("halfAngleRad"), "beam.halfAngleRad")
    if half_angle < 0:
        raise InvalidInput("beam.halfAngleRad must not be negative")
    source = beam.get("source")
    if source not in SOURCE_VALUES:
        raise InvalidInput("beam.source must be one of %s" % (SOURCE_VALUES,))
    clock = number_or_null(beam.get("clockBoundS"), "beam.clockBoundS")
    if clock is not None and clock < 0:
        raise InvalidInput("beam.clockBoundS must not be negative")
    identity = beam.get("returnIdentity")
    if identity not in RETURN_VALUES:
        raise InvalidInput("beam.returnIdentity must be one of %s" % (RETURN_VALUES,))
    direction = beam.get("direction", [0.0, 0.0, 1.0])
    direction = np.array(triple(direction, "beam.direction"), float)
    norm = float(np.linalg.norm(direction))
    if not math.isfinite(norm) or norm <= 0:
        raise InvalidInput("beam.direction must be a non-zero vector")
    direction = direction / norm

    heights_value = value.get("heightHypothesesM")
    heights = None
    if heights_value is not None:
        heights = [finite_number(h, "heightHypothesesM[%d]" % index)
                   for index, h in enumerate(require_list(heights_value,
                                                          "heightHypothesesM"))]
        if not heights:
            heights = None
    poses_value = value.get("posePerturbationsRad")
    poses = []
    if poses_value is not None:
        poses = [triple(item, "posePerturbationsRad[%d]" % index)
                 for index, item in enumerate(require_list(poses_value,
                                                           "posePerturbationsRad"))]
    if not poses:
        poses = [[0.0, 0.0, 0.0]]

    surfaces = [_surface(item, "surfaces[%d]" % index)
                for index, item in enumerate(require_list(value.get("surfaces", []),
                                                          "surfaces"))]
    declared = value.get("cameras")
    if declared is not None:
        cameras = list(require_list(declared, "cameras"))
        if len(cameras) < 2 or len(set(cameras)) != len(cameras):
            raise InvalidInput("cameras must list two distinct camera ids")
    else:
        cameras = []
        for surface in surfaces:
            for patch in surface["patches"]:
                if patch["camera"] not in cameras:
                    cameras.append(patch["camera"])

    reasons = []
    blocked = []
    if heights is None:
        blocked.append("the height hypothesis set is unbounded")
    if clock is None:
        blocked.append("the clock bound is unknown")
    if identity == "unresolved":
        blocked.append("the return identity is unresolved")
    if len(cameras) < 2:
        blocked.append("fewer than two camera views are declared, so a shared surface cannot "
                       "be supported in both")
    if source != "surveyed":
        reasons.append("beam source is %s: geometric overlap only, not verified shared CBH"
                       % source)
    if clock is not None:
        reasons.append("a bounded clock scalar is a declared hypothesis, not an overlapping "
                       "acquisition/integration window")

    hypotheses = []
    for height in heights or []:
        per_pose = []
        pose_reasons = []
        for pose in poses:
            posed = _rotation(pose) @ direction
            centre_radius, refusal = _footprint(aperture, posed, half_angle, height)
            if centre_radius is None:
                per_pose.append(None)
                pose_reasons.append(refusal)
                continue
            centre, radius = centre_radius
            # The patch must be on the SAME surface in every camera: support from camera 1 on
            # one layer and camera 2 on another is not one shared surface. A camera's state at
            # this footprint: support if a support patch covers it, empty if an observed
            # no-return region covers it, otherwise uncovered. An uncovered footprint is not
            # evidence of a miss (it may be a hole inside support).
            by_camera = {}
            for camera in cameras:
                # The footprint is finite: its edge may meet a patch even when its centre
                # does not; patches stay finite support regions, never inferred surfaces.
                covered = [patch for surface in surfaces for patch in surface["patches"]
                           if patch["camera"] == camera
                           and float(np.linalg.norm(patch["centre"] - centre))
                           <= patch["radius"] + radius]
                by_camera[camera] = {
                    "support": set(patch["surfaceId"] for patch in covered
                                   if patch["state"] == "support"),
                    "empty": set(patch["surfaceId"] for patch in covered
                                 if patch["state"] == "no_return"),
                }
            shared_support = None
            shared_empty = None
            for camera in cameras:
                shared_support = (by_camera[camera]["support"] if shared_support is None
                                  else shared_support & by_camera[camera]["support"])
                shared_empty = (by_camera[camera]["empty"] if shared_empty is None
                                else shared_empty & by_camera[camera]["empty"])
            shared_support = shared_support or set()
            shared_empty = shared_empty or set()
            states = {camera: ("support" if by_camera[camera]["support"] else
                               "empty" if by_camera[camera]["empty"] else "uncovered")
                      for camera in cameras}
            if not cameras:
                per_pose.append(None)
                pose_reasons.append("no supported patch in any camera")
            elif shared_support:
                per_pose.append(True)
            elif shared_empty:
                per_pose.append(False)
                pose_reasons.append("observed no-return footprint in every camera on one "
                                    "surface at %.3f m under pose %s"
                                    % (float(height), pose))
            elif any(states[camera] == "uncovered" for camera in cameras):
                per_pose.append(None)
                pose_reasons.append("footprint not observed by %s at %.3f m under pose %s"
                                    % (", ".join(camera for camera in cameras
                                                 if states[camera] == "uncovered"),
                                       float(height), pose))
            else:
                per_pose.append(None)
                pose_reasons.append("no single surface is supported or observed empty by "
                                    "every camera at %.3f m under pose %s"
                                    % (float(height), pose))
        if per_pose and all(item is True for item in per_pose):
            hit = True
            why = "footprint meets a supported patch in every camera under every pose"
        elif per_pose and all(item is False for item in per_pose):
            hit = False
            why = "exclusion supported over the entire declared pose set"
        else:
            hit = None
            why = "; ".join(pose_reasons) or "unsupported or uncovered hypothesis"
        hypotheses.append({"heightM": round(float(height), 6),
                           "hit": hit, "reason": why})

    if blocked:
        verdict = "indeterminate"
        reasons.extend(blocked)
    elif not hypotheses:
        verdict = "indeterminate"
        reasons.append("no height hypothesis was declared")
    elif all(item["hit"] is True for item in hypotheses):
        verdict = "hit"
    elif all(item["hit"] is False for item in hypotheses):
        verdict = "miss"
    else:
        verdict = "indeterminate"
        reasons.append("the declared hypotheses mix hit, miss and uncovered cases")

    # A beam-overlap hit is observability of a supported patch from both cameras under the
    # declared hypotheses; it is NOT verification of a shared cloud base. Verification needs
    # independently labeled keys and is reported only by the evaluation stage, so this stage
    # never sets a verified claim, even for a surveyed beam with a bounded clock.
    verified = False
    if verdict == "hit":
        reasons.append("a direct-overlap hit is observability, not a verified shared CBH")
    return {
        "schemaVersion": SCHEMA_VERSION,
        "stage": "overlap",
        "datum": datum,
        "verdict": verdict,
        "verified": bool(verified),
        "hypotheses": hypotheses,
        "reasons": reasons,
    }
