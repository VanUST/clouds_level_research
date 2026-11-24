# PURPOSE: Vendored copy of the v1 implementation for the new pipeline (cbh).
# SOURCE: archive/v1/src/clouds/matching/matchers.py at tag v1-frozen-2026-11-24
#         (git show v1-frozen-2026-11-24:src/clouds/matching/matchers.py is the byte-identical original).
# CHANGES AT COPY: The matcher backends not used by the new pipeline were deleted (kept: kornia_loftr, roma); the remaining bodies are unchanged; package path clouds.* -> cbh.* where imported.
#         This 6-line header is the only other addition.
# KEYWORDS: vendored, cbh, provenance
# PURPOSE: Switchable feature matcher backends for stereo image matching.
#          Provides a unified interface with multiple backend options (Kornia LoFTR, MatchAnything Eloftr).
# INPUTS: Backend name (str), two images (np.ndarray), config dict.
# OUTPUTS: Tuple of (keypoints0, keypoints1) as np.ndarrays.
# KEYWORDS: feature_matcher, loftr, eloftr, matchanything, switchable, backend, stereo
import sys
import os
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
_REGISTRY = {}


def register_backend(name):
    """Decorator to register a matcher backend factory."""
    def decorator(fn):
        _REGISTRY[name] = fn
        return fn
    return decorator


def get_available_backends():
    """Return list of registered backend names."""
    return list(_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Kornia LoFTR (default)
# ---------------------------------------------------------------------------

# PURPOSE: Create a Kornia LoFTR matcher instance and return a callable that accepts two images
#          and returns (kp0, kp1) keypoint arrays.
# INPUTS: config (dict with match_thresh key), device (str)
# OUTPUTS: callable (img0, img1, visualize=False) -> (np.ndarray, np.ndarray)
# KEYWORDS: kornia, loftr, factory, matcher
@register_backend("kornia_loftr")
def _make_kornia_loftr(config, device="cpu"):
    import cv2
    import torch
    import kornia as K
    import numpy as np

    default_cfg = {
        "backbone_type": "ResNetFPN",
        "resolution": (8, 2),
        "fine_window_size": 5,
        "fine_concat_coarse_feat": True,
        "resnetfpn": {"initial_dim": 128, "block_dims": [128, 196, 256]},
        "coarse": {
            "d_model": 256, "d_ffn": 256, "nhead": 8,
            "layer_names": ["self", "cross", "self", "cross", "self", "cross", "self", "cross"],
            "attention": "linear", "temp_bug_fix": False,
        },
        "match_coarse": {
            "thr": config.get("match_threshold", 0.5),
            "border_rm": 2, "match_type": "dual_softmax",
            "dsmax_temperature": 0.1, "skh_iters": 3,
            "skh_init_bin_score": 1.0, "skh_prefilter": True,
            "train_coarse_percent": 0.4, "train_pad_num_gt_min": 200,
        },
        "fine": {
            "d_model": 128, "d_ffn": 128, "nhead": 8,
            "layer_names": ["self", "cross"], "attention": "linear",
        },
    }

    matcher = K.feature.LoFTR(pretrained="outdoor", config=default_cfg).to(device)
    matcher.eval()

    def _match(img1, img2, visualize=False, return_conf=False):
        # No torch.cuda.empty_cache() here: it forces a device-wide cache flush on
        # every pair (measured 19 ms/frame in the cProfile of a 40-frame
        # evaluation) and buys nothing — the caching allocator already reuses the
        # blocks this model frees, and the peak stays well inside 24 GB.
        img1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
        img2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2
        t1 = K.image_to_tensor(img1_gray, False).float() / 255.0
        t2 = K.image_to_tensor(img2_gray, False).float() / 255.0
        t1, t2 = t1.to(device), t2.to(device)
        with torch.no_grad():
            corr = matcher({"image0": t1, "image1": t2})
        kp0 = corr["keypoints0"].cpu().numpy()
        kp1 = corr["keypoints1"].cpu().numpy()
        conf = corr.get("confidence", None)
        if conf is not None:
            conf = conf.cpu().numpy()
        if visualize:
            from ..viz.plots import visualize_loftr_matches
            visualize_loftr_matches(img1, img2, kp0, kp1)
        if return_conf and conf is not None:
            return kp0, kp1, conf
        return kp0, kp1

    # PURPOSE: Match many pairs in few forward passes. The pipeline runs one
    #          640x640 pair per forward pass while the GPU sits near idle, so this
    #          is purely a throughput measure for development and batch evaluation;
    #          it produces the same correspondences as _match, one pair at a time.
    # INPUTS: gray_pairs (list of (gray1, gray2) 2-D uint8 arrays), batch_size.
    # OUTPUTS: list of (kp0, kp1) in the same order. kornia pads a batch to the
    #          The batch output is a flat match list plus a batch_indexes array, so
    #          each item's matches are recovered by selecting on that index.
    # KEYWORDS: batching, throughput, loftr
    def _match_batch(gray_pairs, batch_size=8):
        results = []
        for start in range(0, len(gray_pairs), batch_size):
            chunk = gray_pairs[start:start + batch_size]
            # image_to_tensor yields (1, 1, H, W) for a 2-D grayscale array, i.e.
            # an already-batched single channel image, so concatenating along dim 0
            # gives the (B, 1, H, W) the backbone wants.
            t1 = torch.cat([K.image_to_tensor(a, False).float() / 255.0
                            for a, _ in chunk], 0).to(device)
            t2 = torch.cat([K.image_to_tensor(b, False).float() / 255.0
                            for _, b in chunk], 0).to(device)
            with torch.no_grad():
                corr = matcher({"image0": t1, "image1": t2})
            # For a batch, kornia returns a FLAT list of matches plus a parallel
            # batch_indexes array saying which pair each match came from. There is
            # no padding to strip, so no compute is wasted on a rich frame.
            k0 = corr["keypoints0"].detach().cpu().numpy()
            k1 = corr["keypoints1"].detach().cpu().numpy()
            idx = corr.get("batch_indexes")
            idx = (idx.detach().cpu().numpy().astype(int) if idx is not None
                   else np.zeros(len(k0), dtype=int))
            for i in range(len(chunk)):
                take = idx == i
                results.append((k0[take], k1[take]))
        return results

    _match.match_batch = _match_batch
    return _match


# ---------------------------------------------------------------------------
# MatchAnything Eloftr
# ---------------------------------------------------------------------------

# PURPOSE: Create a MatchAnything Eloftr matcher instance and return a callable that accepts two images
#          and returns (kp0, kp1) keypoint arrays. Requires third_party/MatchAnything to be set up.
# INPUTS: config (dict with match_threshold, img_resize, model_path, third_party_dir keys), device (str)
# OUTPUTS: callable (img0, img1, visualize=False) -> (np.ndarray, np.ndarray)
# KEYWORDS: matchanything, eloftr, efficient_loftr, factory, matcher
@register_backend("roma")
def _make_roma(config, device="cpu"):
    import cv2
    import torch
    from PIL import Image
    from romatch import roma_outdoor

    torch_device = torch.device(device)
    amp = torch.float16 if torch_device.type == "cuda" else torch.float32
    model = roma_outdoor(
        device=torch_device,
        amp_dtype=amp,
        coarse_res=int(config.get("coarse_res", 560)),
        upsample_res=int(config.get("upsample_res", 864)),
        symmetric=True,
        use_custom_corr=bool(config.get("use_custom_corr", False)),
        upsample_preds=bool(config.get("upsample_preds", True)),
    )
    stride = int(config.get("grid_stride", 4))
    cert_thresh = float(config.get("certainty_threshold", 0.5))

    def _match(img1, img2, visualize=False, return_conf=False):
        rgb1 = cv2.cvtColor(img1, cv2.COLOR_BGR2RGB) if img1.ndim == 3 else cv2.cvtColor(img1, cv2.COLOR_GRAY2RGB)
        rgb2 = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB) if img2.ndim == 3 else cv2.cvtColor(img2, cv2.COLOR_GRAY2RGB)
        h, w = rgb1.shape[:2]
        with torch.no_grad():
            warp, certainty = model.match(Image.fromarray(rgb1), Image.fromarray(rgb2))
        # match() returns (warp, certainty) on the upsampled grid; for symmetric
        # matching the width is doubled and the first half is the A->B direction.
        # In that half the four channels are ABSOLUTE coordinates, not a flow:
        # (x_A, y_A, x_B, y_B), each normalised to [-1, 1] over the match grid.
        # This was verified on the real frames with a known-shift test — with B
        # translated by +5 px the third channel moves by +5 px, while on an
        # image paired with itself channels 2,3 equal channels 0,1 to 0.02 px
        # (experiments/matchers/_diag_roma4.py).
        warp = warp[0].detach().cpu().numpy()          # (H, 2W, 4)
        certainty = certainty[0].detach().cpu().numpy()  # (H, 2W)
        hw = warp.shape[1] // 2
        ab = warp[:, :hw]                              # (x_A, y_A, x_B, y_B)
        cert = certainty[:, :hw]
        yy, xx = np.mgrid[0:ab.shape[0]:stride, 0:ab.shape[1]:stride]
        q = ab[yy, xx]
        c = cert[yy, xx]
        # normalized [-1,1] over the (square) match grid -> original pixels
        k0 = np.stack([(q[..., 0] + 1.0) * 0.5 * w, (q[..., 1] + 1.0) * 0.5 * h], axis=-1)
        k1 = np.stack([(q[..., 2] + 1.0) * 0.5 * w, (q[..., 3] + 1.0) * 0.5 * h], axis=-1)
        k0 = k0.reshape(-1, 2)
        k1 = k1.reshape(-1, 2)
        conf = c.reshape(-1)
        inside = ((k0[:, 0] >= 0) & (k0[:, 0] < w) & (k0[:, 1] >= 0) & (k0[:, 1] < h)
                  & (k1[:, 0] >= 0) & (k1[:, 0] < w) & (k1[:, 1] >= 0) & (k1[:, 1] < h))
        keep = inside & (conf >= cert_thresh)
        k0, k1, conf = k0[keep], k1[keep], conf[keep]
        if visualize and len(k0) > 0:
            from ..viz.plots import visualize_loftr_matches
            visualize_loftr_matches(img1, img2, k0, k1)
        if return_conf:
            return k0, k1, conf
        return k0, k1

    return _match


# ---------------------------------------------------------------------------
# RoMa-Ω (romaomega) — VGGT-Ω backbone, released 2026-09 (opt-in)
# ---------------------------------------------------------------------------

# PURPOSE: Create the RoMa-Ω dense matcher (RoMa v2 architecture with the DINOv3
#          backbone replaced by VGGT-Ω) and expose the same callable the pipeline
#          uses for RoMa v1. The released model is a separate project and lives in
#          a separate Python environment; this backend imports it lazily, so the
#          clouds package keeps working when it is absent.
# INPUTS: config keys: repo_dir (or ROMA_OMEGA_DIR), vggt_checkpoint (or
#         VGGT_OMEGA_CHECKPOINT), checkpoint, setting, grid_stride,
#         certainty_threshold; device.
# OUTPUTS: callable (img0, img1, visualize=False, return_conf=False) ->
#          (kp0, kp1) or (kp0, kp1, confidence).
# KEYWORDS: roma_omega, vggt_omega, dense, zero_shot, factory, opt_in
def create_matcher(backend_name, config=None, device=None):
    """
    Create a feature matcher function for the specified backend.

    Args:
        backend_name: One of 'kornia_loftr' or 'matchanything_eloftr'.
        config: Configuration dict passed to the backend factory.
        device: Torch device string. Auto-detected if None.

    Returns:
        A callable: match(img0, img1, visualize=False) -> (np.ndarray, np.ndarray)
    """
    if backend_name not in _REGISTRY:
        raise ValueError(
            f"Unknown matcher backend '{backend_name}'. "
            f"Available: {get_available_backends()}"
        )
    if config is None:
        config = {}
    if device is None:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    factory = _REGISTRY[backend_name]
    return factory(config, device)
