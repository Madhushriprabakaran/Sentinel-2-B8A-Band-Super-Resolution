"""Genuine PSNR and SSIM evaluation across the validation split (no fabricated numbers)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import TensorDataset, random_split

from dashboard.inference import (
    DATASET_DIR,
    MODEL_SPECS,
    NORM_V1,
    NORM_V3,
    compute_shared_stretch,
    get_device,
    get_model,
    render_gray_png,
    render_heatmap_png,
    render_rgb_png,
)

TOTAL_PATCHES = 204
TRAIN_COUNT = 183
VAL_COUNT = 21
SPLIT_SEED = 42

_VAL_CACHE: dict[str, Any] | None = None


def _load_v2_validation_arrays() -> tuple[np.ndarray, np.ndarray, list[int]]:
    patches_dir = DATASET_DIR / "patches_v2"
    inputs = [np.load(patches_dir / f"input_{i}.npy") for i in range(TOTAL_PATCHES)]
    targets = [np.load(patches_dir / f"target_{i}.npy") for i in range(TOTAL_PATCHES)]

    x_tensor = torch.tensor(np.array(inputs), dtype=torch.float32) / NORM_V3
    y_tensor = torch.tensor(np.array(targets), dtype=torch.float32).unsqueeze(1) / NORM_V3

    dataset = TensorDataset(x_tensor, y_tensor)
    _, val_subset = random_split(
        dataset, [TRAIN_COUNT, VAL_COUNT], generator=torch.Generator().manual_seed(SPLIT_SEED)
    )
    indices = list(val_subset.indices)
    return x_tensor.numpy()[indices], y_tensor.numpy()[indices], indices


def _load_v1_validation_arrays() -> tuple[np.ndarray, np.ndarray, list[int]]:
    patches_dir = DATASET_DIR / "patches"
    inputs = [np.load(patches_dir / f"input_{i}.npy") for i in range(TOTAL_PATCHES)]
    targets = [np.load(patches_dir / f"target_{i}.npy") for i in range(TOTAL_PATCHES)]

    x_tensor = torch.tensor(np.array(inputs), dtype=torch.float32) / NORM_V1
    x_tensor = F.interpolate(x_tensor, size=(32, 32), mode="area")
    y_tensor = torch.tensor(np.array(targets), dtype=torch.float32).unsqueeze(1) / NORM_V1

    dataset = TensorDataset(x_tensor, y_tensor)
    _, val_subset = random_split(
        dataset, [TRAIN_COUNT, VAL_COUNT], generator=torch.Generator().manual_seed(SPLIT_SEED)
    )
    indices = list(val_subset.indices)
    return x_tensor.numpy()[indices], y_tensor.numpy()[indices], indices


def _score_pair(target: np.ndarray, pred: np.ndarray) -> tuple[float, float, float, float]:
    psnr_val = float(peak_signal_noise_ratio(target, pred, data_range=1.0))
    ssim_val = float(structural_similarity(target, pred, data_range=1.0))
    mae_val = float(np.mean(np.abs(target - pred)))
    mse_val = float(np.mean((target - pred) ** 2))
    mu_sq = float(np.mean(target) ** 2)
    sre_val = float(10.0 * np.log10(max(mu_sq, 1e-12) / max(mse_val, 1e-12)))
    return psnr_val, ssim_val, sre_val, mae_val


def compute_validation_benchmark() -> dict[str, Any]:
    """Compute real PSNR, SSIM, and MAE on the 21 validation patches for V3, V2, V1, and Bicubic."""
    global _VAL_CACHE
    if _VAL_CACHE is not None:
        return _VAL_CACHE

    device = get_device()
    x_v2, y_v2, patch_indices = _load_v2_validation_arrays()
    x_v1, y_v1, _ = _load_v1_validation_arrays()

    model_v3 = get_model("v3")
    model_v2 = get_model("v2") if MODEL_SPECS["v2"]["weights"].exists() else None
    model_v1 = get_model("v1") if MODEL_SPECS["v1"]["weights"].exists() else None

    per_patch: list[dict[str, Any]] = []

    with torch.no_grad():
        for val_idx in range(VAL_COUNT):
            x5 = torch.from_numpy(x_v2[val_idx : val_idx + 1]).to(device)
            gt5 = y_v2[val_idx, 0]

            pred_v3 = np.clip(model_v3(x5).squeeze().cpu().numpy(), 0.0, 1.0)
            bic5 = np.clip(
                F.interpolate(x5[:, 4:5], size=(64, 64), mode="bicubic", align_corners=False)
                .squeeze()
                .cpu()
                .numpy(),
                0.0,
                1.0,
            )

            v3_psnr, v3_ssim, v3_sre, v3_mae = _score_pair(gt5, pred_v3)
            b5_psnr, b5_ssim, b5_sre, b5_mae = _score_pair(gt5, bic5)

            entry: dict[str, Any] = {
                "val_index": val_idx,
                "patch_id": int(patch_indices[val_idx]),
                "v3_psnr": round(v3_psnr, 4),
                "v3_ssim": round(v3_ssim, 5),
                "v3_sre": round(v3_sre, 4),
                "v3_mae": round(v3_mae, 6),
                "bicubic_psnr": round(b5_psnr, 4),
                "bicubic_ssim": round(b5_ssim, 5),
                "bicubic_sre": round(b5_sre, 4),
                "bicubic_mae": round(b5_mae, 6),
                "psnr_gain_vs_bicubic": round(v3_psnr - b5_psnr, 4),
                "ssim_gain_vs_bicubic": round(v3_ssim - b5_ssim, 5),
                "sre_gain_vs_bicubic": round(v3_sre - b5_sre, 4),
            }

            if model_v2 is not None:
                pred_v2 = np.clip(model_v2(x5).squeeze().cpu().numpy(), 0.0, 1.0)
                v2_psnr, v2_ssim, v2_sre, v2_mae = _score_pair(gt5, pred_v2)
                entry["v2_psnr"] = round(v2_psnr, 4)
                entry["v2_ssim"] = round(v2_ssim, 5)
                entry["v2_sre"] = round(v2_sre, 4)
                entry["v2_mae"] = round(v2_mae, 6)

            if model_v1 is not None:
                x10 = torch.from_numpy(x_v1[val_idx : val_idx + 1]).to(device)
                gt10 = y_v1[val_idx, 0]
                pred_v1 = np.clip(model_v1(x10).squeeze().cpu().numpy(), 0.0, 1.0)
                bic10 = np.clip(
                    F.interpolate(x10[:, 9:10], size=(64, 64), mode="bicubic", align_corners=False)
                    .squeeze()
                    .cpu()
                    .numpy(),
                    0.0,
                    1.0,
                )
                v1_psnr, v1_ssim, v1_sre, v1_mae = _score_pair(gt10, pred_v1)
                b10_psnr, b10_ssim, b10_sre, _ = _score_pair(gt10, bic10)
                entry["v1_psnr"] = round(v1_psnr, 4)
                entry["v1_ssim"] = round(v1_ssim, 5)
                entry["v1_sre"] = round(v1_sre, 4)
                entry["v1_mae"] = round(v1_mae, 6)
                entry["bicubic_v1_psnr"] = round(b10_psnr, 4)
                entry["bicubic_v1_ssim"] = round(b10_ssim, 5)
                entry["bicubic_v1_sre"] = round(b10_sre, 4)

            per_patch.append(entry)

    def _mean(key: str) -> float | None:
        vals = [row[key] for row in per_patch if key in row]
        return round(float(np.mean(vals)), 4) if vals else None

    def _mean_ssim(key: str) -> float | None:
        vals = [row[key] for row in per_patch if key in row]
        return round(float(np.mean(vals)), 5) if vals else None

    v3_mean_psnr = _mean("v3_psnr") or 0.0
    v3_mean_ssim = _mean_ssim("v3_ssim") or 0.0
    v3_mean_sre = _mean("v3_sre") or 0.0
    bic_mean_psnr = _mean("bicubic_psnr") or 0.0
    bic_mean_ssim = _mean_ssim("bicubic_ssim") or 0.0
    bic_mean_sre = _mean("bicubic_sre") or 0.0

    summary = {
        "validation_count": VAL_COUNT,
        "train_count": TRAIN_COUNT,
        "total_patches": TOTAL_PATCHES,
        "split_seed": SPLIT_SEED,
        "v3": {
            "mean_psnr": v3_mean_psnr,
            "mean_ssim": v3_mean_ssim,
            "mean_sre": v3_mean_sre,
            "min_psnr": round(min(r["v3_psnr"] for r in per_patch), 4),
            "max_psnr": round(max(r["v3_psnr"] for r in per_patch), 4),
            "psnr_gain_vs_bicubic": round(v3_mean_psnr - bic_mean_psnr, 4),
            "ssim_gain_vs_bicubic": round(v3_mean_ssim - bic_mean_ssim, 5),
            "sre_gain_vs_bicubic": round(v3_mean_sre - bic_mean_sre, 4),
            "patches_beating_bicubic": sum(
                1 for r in per_patch if r["v3_psnr"] > r["bicubic_psnr"]
            ),
        },
        "bicubic_5band": {
            "mean_psnr": bic_mean_psnr,
            "mean_ssim": bic_mean_ssim,
            "mean_sre": bic_mean_sre,
        },
        "v2": (
            {
                "mean_psnr": _mean("v2_psnr"),
                "mean_ssim": _mean_ssim("v2_ssim"),
                "mean_sre": _mean("v2_sre"),
            }
            if model_v2 is not None
            else None
        ),
        "v1": (
            {
                "mean_psnr": _mean("v1_psnr"),
                "mean_ssim": _mean_ssim("v1_ssim"),
                "mean_sre": _mean("v1_sre"),
                "bicubic_10band_psnr": _mean("bicubic_v1_psnr"),
                "bicubic_10band_ssim": _mean_ssim("bicubic_v1_ssim"),
                "bicubic_10band_sre": _mean("bicubic_v1_sre"),
            }
            if model_v1 is not None
            else None
        ),
    }

    _VAL_CACHE = {"summary": summary, "patches": per_patch}
    return _VAL_CACHE


def get_validation_patch_detail(val_idx: int) -> dict[str, Any]:
    if val_idx < 0 or val_idx >= VAL_COUNT:
        raise ValueError(f"Validation patch index must be between 0 and {VAL_COUNT - 1}.")

    benchmark = compute_validation_benchmark()
    patch_metrics = benchmark["patches"][val_idx]

    device = get_device()
    x_v2, y_v2, _ = _load_v2_validation_arrays()
    x_v1, _, _ = _load_v1_validation_arrays()

    x5_np = x_v2[val_idx]
    gt5 = y_v2[val_idx, 0]
    low_b8a = np.clip(x5_np[4], 0.0, 1.0)

    x5_t = torch.from_numpy(x5_np).unsqueeze(0).to(device)
    model_v3 = get_model("v3")
    with torch.no_grad():
        pred_v3 = np.clip(model_v3(x5_t).squeeze().cpu().numpy(), 0.0, 1.0)
        bic5 = np.clip(
            F.interpolate(x5_t[:, 4:5], size=(64, 64), mode="bicubic", align_corners=False)
            .squeeze()
            .cpu()
            .numpy(),
            0.0,
            1.0,
        )

        pred_v2 = None
        if MODEL_SPECS["v2"]["weights"].exists():
            pred_v2 = np.clip(get_model("v2")(x5_t).squeeze().cpu().numpy(), 0.0, 1.0)

        pred_v1 = None
        if MODEL_SPECS["v1"]["weights"].exists():
            x10_t = torch.from_numpy(x_v1[val_idx]).unsqueeze(0).to(device)
            pred_v1 = np.clip(get_model("v1")(x10_t).squeeze().cpu().numpy(), 0.0, 1.0)

    arrays_for_stretch = [gt5, low_b8a, bic5, pred_v3]
    if pred_v2 is not None:
        arrays_for_stretch.append(pred_v2)
    lo, hi = compute_shared_stretch(arrays_for_stretch)

    err_v3 = np.abs(pred_v3 - gt5)
    err_bic = np.abs(bic5 - gt5)
    err_peak = max(float(np.percentile(err_bic, 99.5)), float(np.percentile(err_v3, 99.5)), 1e-5)

    err_v3_png, _ = render_heatmap_png(err_v3, vmax=err_peak)
    err_bic_png, _ = render_heatmap_png(err_bic, vmax=err_peak)

    previews: dict[str, Any] = {
        "ground_truth": render_gray_png(gt5, lo, hi),
        "low_res_b8a": render_gray_png(low_b8a, lo, hi, upscale_nearest_2x=True),
        "bicubic_2x": render_gray_png(bic5, lo, hi),
        "v3_reconstructed": render_gray_png(pred_v3, lo, hi),
        "error_v3": err_v3_png,
        "error_bicubic": err_bic_png,
        "rgb_composite": render_rgb_png(x5_np[2], x5_np[1], x5_np[0], upscale_2x=True),
        "error_peak": round(err_peak, 5),
    }
    if pred_v2 is not None:
        previews["v2_reconstructed"] = render_gray_png(pred_v2, lo, hi)
    if pred_v1 is not None:
        previews["v1_reconstructed"] = render_gray_png(pred_v1, lo, hi)

    return {
        "val_index": val_idx,
        "patch_id": patch_metrics["patch_id"],
        "reference_available": True,
        "input_shape": [5, 32, 32],
        "output_shape": [64, 64],
        "metrics": patch_metrics,
        "previews": previews,
    }


def get_dataset_manifest_summary() -> dict[str, Any]:
    manifest_path = DATASET_DIR / "manifest.json"
    if not manifest_path.exists():
        return {"available": False}

    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = raw.get("files", [])
    scenes: dict[str, dict[str, Any]] = {}
    for entry in files:
        item_id = entry.get("item_id", "unknown")
        scene = scenes.setdefault(
            item_id,
            {
                "item_id": item_id,
                "platform": entry.get("platform"),
                "datetime": entry.get("datetime"),
                "cloud_cover": entry.get("cloud_cover"),
                "bands": [],
            },
        )
        scene["bands"].append(
            {
                "band": entry.get("asset_key"),
                "resolution_m": entry.get("resolution"),
                "dimensions": entry.get("dimensions"),
            }
        )

    return {
        "available": True,
        "collection": raw.get("collection"),
        "crs": raw.get("crs"),
        "bbox": raw.get("bbox"),
        "datetime_range": raw.get("datetime_range"),
        "file_count": len(files),
        "scenes": list(scenes.values()),
    }
