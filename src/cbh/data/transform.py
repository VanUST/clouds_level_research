# PURPOSE: The FRAME-TRANSFORM RECORD of one prepared pair, as a value that travels WITH the
#          points instead of being re-derived by every consumer. docs/research/code-organisation.md
#          §2 gives the preparation stage its contract: "пара + версия калибровки + режим → два
#          кропа и запись преобразования: исходные кадры, направление M, фактические начало и
#          размер кропа, версия маски". Until now that record did not exist as a value: the crop
#          origin was recomputed wherever it was needed, so a consumer could silently add another
#          crop's origin (the archive's 640 instead of 694/645) and the points moved while du did
#          not. Preparation (cbh.data.matches.prepare) produces the record; the point lifting
#          (lift) and the ray construction (cbh.geometry.model.world_point) take it from there,
#          and each consumer REFUSES a record whose version, matrix direction or mask version is
#          not the one it reads — it never substitutes a default origin (§8.2 of the same doc:
#          "проверять соответствие начала производителю; при неизвестном формате дампа — отказ").
# INPUTS: (producer) the two source frame paths, the calibration record, the crop size.
#         (consumer) the record attached to the matches or read back from stored data.
# OUTPUTS: FrameTransform, its JSON form, the points lifted to the full frame, TransformMismatch.
# KEYWORDS: conventions, frame_transform, crop_origin, matrix_direction, mask_version, refusal
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cbh.conventions import (CROP_PX, MATRIX_DIRECTION, affine, affine_from_rows, camera_centres,
                             crop_origin)
from cbh.data.mask import MASK_VERSION

TRANSFORM_VERSION = "cbh.frame-transform/1"


class TransformMismatch(RuntimeError):
    """A consumer was handed a frame-transform record it cannot use: refuse, never default."""


@dataclass(frozen=True)
class FrameTransform:
    """What the preparation of one pair actually did: which frames, which direction M is stored in,
    the crop the matcher saw, and which mask rule was applied to the matches of that crop."""
    version: str            # TRANSFORM_VERSION of the production; a consumer reads one version only
    frames: tuple           # the two source frames, camera 1 then camera 2
    matrix_direction: str   # the direction M is stored in, cbh.conventions.MATRIX_DIRECTION
    matrix: tuple           # 2x3 M in that direction, the rows exactly as the calibration carries them
    crop_origin: tuple      # the crop's top-left corner in that frame's own pixels, whole px
    crop_size: tuple        # (rows, columns) of the crop, px
    mask_version: str       # the mask rule that selected the matches, cbh.data.mask.MASK_VERSION

    def matrix_2x3(self):
        """M in its declared direction, from the record and not from the calibration again."""
        return affine_from_rows(self.matrix)

    def as_json(self):
        """The record as data, so a dump or an artifact can carry it."""
        return {"version": self.version, "frames": [str(f) for f in self.frames],
                "matrix_direction": self.matrix_direction,
                "matrix_2x3": [[float(x) for x in row] for row in self.matrix],
                "crop_origin_px": [int(self.crop_origin[0]), int(self.crop_origin[1])],
                "crop_size_px": [int(self.crop_size[0]), int(self.crop_size[1])],
                "mask_version": self.mask_version}

    @classmethod
    def from_json(cls, payload):
        """Read back a record that travelled with data. Nothing is filled in: a missing field is a
        KeyError here, not a default downstream."""
        return cls(version=str(payload["version"]),
                   frames=tuple(str(f) for f in payload["frames"]),
                   matrix_direction=str(payload["matrix_direction"]),
                   matrix=tuple(tuple(float(x) for x in row) for row in payload["matrix_2x3"]),
                   crop_origin=(int(payload["crop_origin_px"][0]), int(payload["crop_origin_px"][1])),
                   crop_size=(int(payload["crop_size_px"][0]), int(payload["crop_size_px"][1])),
                   mask_version=str(payload["mask_version"]))


def build(frame1, frame2, calibration, crop=CROP_PX):
    """Preparation's product: the record of the crop it is about to take and of the matrix it
    warps with. The origin is computed once, here, by the crop rule of cbh.conventions."""
    _c1, c2 = camera_centres(calibration)
    origin = crop_origin(c2, crop)
    return FrameTransform(version=TRANSFORM_VERSION,
                          frames=(str(frame1), str(frame2)),
                          matrix_direction=MATRIX_DIRECTION,
                          matrix=tuple(tuple(float(x) for x in row) for row in affine(calibration)),
                          crop_origin=(int(origin[0]), int(origin[1])),
                          crop_size=(int(crop), int(crop)),
                          mask_version=MASK_VERSION)


def require(record):
    """The check every consumer runs before using a record: a record of another version, direction
    or mask is a refusal. Substituting the current convention here is what the migration forbids."""
    if not isinstance(record, FrameTransform):
        raise TransformMismatch("frame transform: a FrameTransform is required, got %s"
                                % type(record).__name__)
    if record.version != TRANSFORM_VERSION:
        raise TransformMismatch(
            "frame transform version %r is not the version this consumer reads (%r): the crop "
            "origin and the matrix direction of that preparation are unknown, so no point is "
            "lifted and no ray is built" % (record.version, TRANSFORM_VERSION))
    if record.matrix_direction != MATRIX_DIRECTION:
        raise TransformMismatch(
            "frame transform matrix direction %r is not %r: the points would be mapped through the "
            "inverse matrix" % (record.matrix_direction, MATRIX_DIRECTION))
    if record.mask_version != MASK_VERSION:
        raise TransformMismatch(
            "frame transform mask version %r is not %r: the matches of that crop were selected by "
            "another rule" % (record.mask_version, MASK_VERSION))
    return record


def lift(points, record):
    """Crop pixels -> the full frame the crop was taken from, by the record's own origin."""
    require(record)
    p = np.asarray(points, float).reshape(-1, 2)
    return p + np.array(record.crop_origin, float)
