"""Model loading, streaming 5-band GeoTIFF validation, sliding-window tiled inference, and export."""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
from affine import Affine
from PIL import Image
from rasterio.windows import Window

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
SRC_DIR = PROJECT_ROOT / "src"
DATASET_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

BANDS_5 = ("B02", "B03", "B04", "B08", "B8A")
BANDS_10 = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12", "B8A")
NORM_V3 = 30000.0
NORM_V1 = 20000.0

MIN_UPLOAD_DIM = 16
MAX_BROWSER_PREVIEW_DIM = 5000

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "v3": {
        "name": "SuperResolutionModelV3",
        "label": "CNN V3 (Residual + Spectral Attention)",
        "src_file": SRC_DIR / "model_v3.py",
        "class_name": "SuperResolutionModelV3",
        "weights": MODELS_DIR / "b8a_model_v3.pth",
        "bands": BANDS_5,
        "b8a_index": 4,
        "norm_factor": NORM_V3,
        "primary": True,
    },
    "v2": {
        "name": "SuperResolutionModel (v2)",
        "label": "CNN V2 (5-Band Spectral Attention)",
        "src_file": SRC_DIR / "model_v2.py",
        "class_name": "SuperResolutionModel",
        "weights": MODELS_DIR / "b8a_model_v2.pth",
        "bands": BANDS_5,
        "b8a_index": 4,
        "norm_factor": NORM_V3,
        "primary": False,
    },
    "v1": {
        "name": "SuperResolutionModel (v1)",
        "label": "CNN V1 (10-Band Spectral Attention)",
        "src_file": SRC_DIR / "model.py",
        "class_name": "SuperResolutionModel",
        "weights": MODELS_DIR / "b8a_model.pth",
        "bands": BANDS_10,
        "b8a_index": 9,
        "norm_factor": NORM_V1,
        "primary": False,
    },
}

_MODEL_CACHE: dict[str, torch.nn.Module] = {}
_JOB_REGISTRY: dict[str, Path] = {}
_ARTIFACT_REGISTRY: dict[str, Path] = {}


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_class_from_file(file_path: Path, class_name: str, alias: str) -> type:
    spec = importlib.util.spec_from_file_location(alias, str(file_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load model definition from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cls = getattr(module, class_name, None)
    if cls is None:
        raise RuntimeError(f"Class {class_name} not found in {file_path}")
    return cls


def get_model(model_key: str = "v3") -> torch.nn.Module:
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model key '{model_key}'. Choose from {list(MODEL_SPECS)}")
    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key]

    spec = MODEL_SPECS[model_key]
    weights_path: Path = spec["weights"]
    if not weights_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {weights_path}")

    device = get_device()
    cls = _load_class_from_file(spec["src_file"], spec["class_name"], f"b8a_loaded_{model_key}")
    model = cls().to(device)
    try:
        state = torch.load(weights_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    _MODEL_CACHE[model_key] = model
    return model


def get_models_status() -> list[dict[str, Any]]:
    statuses = []
    for key, spec in MODEL_SPECS.items():
        weights_path: Path = spec["weights"]
        statuses.append(
            {
                "key": key,
                "name": spec["name"],
                "label": spec["label"],
                "bands": list(spec["bands"]),
                "norm_factor": spec["norm_factor"],
                "primary": spec["primary"],
                "weights_file": weights_path.name,
                "weights_bytes": weights_path.stat().st_size if weights_path.exists() else 0,
                "available": weights_path.exists() and spec["src_file"].exists(),
                "loaded": key in _MODEL_CACHE,
            }
        )
    return statuses


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _make_blend_window(out_tile: int, out_overlap: int) -> np.ndarray:
    """Create a strictly positive 2D cosine-feathered blending window."""
    if out_overlap <= 0:
        return np.ones((out_tile, out_tile), dtype=np.float32)

    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, out_overlap, dtype=np.float32)))
    ramp = np.clip(ramp, 0.02, 1.0)
    axis = np.ones(out_tile, dtype=np.float32)
    axis[:out_overlap] = ramp
    axis[-out_overlap:] = ramp[::-1]
    return np.outer(axis, axis).astype(np.float32)


def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_shared_stretch(arrays: list[np.ndarray]) -> tuple[float, float]:
    """Compute a shared 2%-98% percentile window across arrays for honest visual comparison."""
    combined = np.concatenate([a.ravel() for a in arrays])
    finite = combined[np.isfinite(combined)]
    if finite.size == 0:
        return 0.0, 1.0
    lo = float(np.percentile(finite, 2.0))
    hi = float(np.percentile(finite, 98.0))
    if hi - lo < 1e-6:
        lo = float(finite.min())
        hi = float(finite.max())
        if hi - lo < 1e-6:
            return lo, lo + 1e-3
    return lo, hi


def render_gray_png(arr: np.ndarray, vmin: float, vmax: float, upscale_nearest_2x: bool = False) -> str:
    scaled = np.clip((arr - vmin) / max(vmax - vmin, 1e-8), 0.0, 1.0)
    u8 = (scaled * 255.0).round().astype(np.uint8)
    img = Image.fromarray(u8, mode="L")
    if upscale_nearest_2x:
        img = img.resize((arr.shape[1] * 2, arr.shape[0] * 2), Image.Resampling.NEAREST)
    return _encode_png_b64(img)


def render_heatmap_png(diff_arr: np.ndarray, vmax: float | None = None) -> tuple[str, float]:
    abs_diff = np.abs(diff_arr).astype(np.float32)
    peak = float(np.percentile(abs_diff, 99.5)) if vmax is None else vmax
    peak = max(peak, 1e-5)
    t = np.clip(abs_diff / peak, 0.0, 1.0)

    stops = np.array([0.0, 0.35, 0.7, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [8, 16, 36],
            [14, 165, 233],
            [250, 204, 21],
            [244, 63, 94],
        ],
        dtype=np.float32,
    )
    rgb = np.zeros((*t.shape, 3), dtype=np.uint8)
    for ch in range(3):
        rgb[..., ch] = np.interp(t, stops, colors[:, ch]).round().astype(np.uint8)
    return _encode_png_b64(Image.fromarray(rgb, mode="RGB")), peak


def render_rgb_png(b04: np.ndarray, b03: np.ndarray, b02: np.ndarray, upscale_2x: bool = True) -> str:
    stack = np.stack([b04, b03, b02], axis=-1)
    lo, hi = compute_shared_stretch([stack])
    scaled = np.clip((stack - lo) / max(hi - lo, 1e-8), 0.0, 1.0)
    u8 = (scaled * 255.0).round().astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if upscale_2x:
        img = img.resize((b04.shape[1] * 2, b04.shape[0] * 2), Image.Resampling.NEAREST)
    return _encode_png_b64(img)


@dataclass
class GeoInputSource:
    """File-backed metadata descriptor for 5-band GeoTIFF inputs (no pixel data held in RAM)."""

    paths: tuple[Path, ...]
    is_stacked: bool
    crs: Any
    transform: Affine
    res: tuple[float, float]
    width: int
    height: int
    source_label: str
    nodata: float | None = None
    window_offset: tuple[int, int] | None = None  # (x0, y0) when reading a sub-window sample


def _validate_dimensions(width: int, height: int) -> None:
    if width < MIN_UPLOAD_DIM or height < MIN_UPLOAD_DIM:
        raise ValueError(
            f"Input image is too small ({width}x{height}). Minimum supported dimensions are {MIN_UPLOAD_DIM}x{MIN_UPLOAD_DIM} pixels."
        )


def open_stacked_geotiff(file_path: Path, filename: str) -> GeoInputSource:
    """Validate a 5-band GeoTIFF file on disk using metadata only."""
    try:
        with rasterio.open(file_path) as src:
            if src.count == 1:
                raise ValueError(
                    f"'{filename}' contains only 1 band. A single B8A image cannot be fed into the 5-band CNN. "
                    "Please upload either a 5-band GeoTIFF ordered [B02, B03, B04, B08, B8A] or 5 separate aligned single-band GeoTIFFs."
                )
            if src.count != 5:
                raise ValueError(
                    f"'{filename}' has {src.count} bands. Expected exactly 5 bands in order: [B02, B03, B04, B08, B8A]."
                )
            _validate_dimensions(src.width, src.height)
            return GeoInputSource(
                paths=(file_path,),
                is_stacked=True,
                crs=src.crs,
                transform=src.transform,
                res=src.res,
                width=src.width,
                height=src.height,
                source_label=filename,
                nodata=src.nodata,
            )
    except rasterio.errors.RasterioIOError as exc:
        raise ValueError(f"'{filename}' is not a valid readable GeoTIFF file: {exc}") from exc


def open_five_band_geotiffs(band_files: dict[str, tuple[Path, str]]) -> GeoInputSource:
    """Validate 5 separate single-band GeoTIFF files on disk using metadata only."""
    missing = [b for b in BANDS_5 if b not in band_files]
    if missing:
        raise ValueError(
            f"Missing required Sentinel-2 band(s): {', '.join(missing)}. "
            "All 5 aligned bands [B02, B03, B04, B08, B8A] are required."
        )

    paths: list[Path] = []
    names: list[str] = []
    ref_crs = None
    ref_transform = None
    ref_shape: tuple[int, int] | None = None
    ref_res: tuple[float, float] = (0.0, 0.0)
    ref_nodata = None

    for band in BANDS_5:
        fpath, fname = band_files[band]
        try:
            with rasterio.open(fpath) as src:
                if src.count < 1:
                    raise ValueError(f"Band {band} ('{fname}') contains no raster bands.")
                _validate_dimensions(src.width, src.height)
                shape = (src.height, src.width)
                if ref_shape is None:
                    ref_shape = shape
                    ref_crs = src.crs
                    ref_transform = src.transform
                    ref_res = src.res
                    ref_nodata = src.nodata
                else:
                    if shape != ref_shape:
                        raise ValueError(
                            f"Spatial dimension mismatch: band {band} ('{fname}') is {src.width}x{src.height}, "
                            f"but B02 is {ref_shape[1]}x{ref_shape[0]}. All 5 bands must be spatially aligned."
                        )
                    if src.crs != ref_crs:
                        raise ValueError(
                            f"CRS mismatch: band {band} ('{fname}') has CRS '{src.crs}', "
                            f"expected '{ref_crs}' to match B02."
                        )
                    if not np.allclose(list(src.transform)[:6], list(ref_transform)[:6], atol=1e-6):
                        raise ValueError(
                            f"Geospatial transform mismatch: band {band} ('{fname}') is not co-registered with B02."
                        )
                paths.append(fpath)
                names.append(fname)
        except rasterio.errors.RasterioIOError as exc:
            raise ValueError(f"Band {band} ('{fname}') is not a valid GeoTIFF: {exc}") from exc

    assert ref_shape is not None and ref_transform is not None
    return GeoInputSource(
        paths=tuple(paths),
        is_stacked=False,
        crs=ref_crs,
        transform=ref_transform,
        res=ref_res,
        width=ref_shape[1],
        height=ref_shape[0],
        source_label=", ".join(names),
        nodata=ref_nodata,
    )


def load_workspace_aligned_sample(crop_size: int = 256) -> GeoInputSource:
    """Reference a center window from existing dataset/aligned/ 20m bands without modifying dataset files."""
    aligned_dir = DATASET_DIR / "aligned"
    paths: list[Path] = []
    for band in BANDS_5:
        band_path = aligned_dir / f"{band}.tif"
        if not band_path.exists():
            raise FileNotFoundError(f"Workspace aligned band not found: {band_path}")
        paths.append(band_path)

    with rasterio.open(paths[0]) as src:
        h, w = src.height, src.width
        ch = min(crop_size, h)
        cw = min(crop_size, w)
        y0 = (h - ch) // 2
        x0 = (w - cw) // 2
        window = Window(x0, y0, cw, ch)
        ref_crs = src.crs
        ref_transform = src.window_transform(window)
        ref_res = src.res

    return GeoInputSource(
        paths=tuple(paths),
        is_stacked=False,
        crs=ref_crs,
        transform=ref_transform,
        res=ref_res,
        width=cw,
        height=ch,
        source_label=f"Workspace Aligned Sample 2024-01-15 ({cw}x{ch} center crop)",
        nodata=None,
        window_offset=(x0, y0),
    )


def _read_5band_window(
    datasets: list[rasterio.DatasetReader],
    source: GeoInputSource,
    col_off: int,
    row_off: int,
    width: int,
    height: int,
) -> np.ndarray:
    ox, oy = source.window_offset if source.window_offset is not None else (0, 0)
    win = Window(ox + col_off, oy + row_off, width, height)
    if source.is_stacked:
        return datasets[0].read([1, 2, 3, 4, 5], window=win).astype(np.float32)
    return np.stack([ds.read(1, window=win).astype(np.float32) for ds in datasets], axis=0)


def _read_b8a_window(
    datasets: list[rasterio.DatasetReader],
    source: GeoInputSource,
    col_off: int,
    row_off: int,
    width: int,
    height: int,
) -> np.ndarray:
    ox, oy = source.window_offset if source.window_offset is not None else (0, 0)
    win = Window(ox + col_off, oy + row_off, width, height)
    if source.is_stacked:
        return datasets[0].read(5, window=win).astype(np.float32)
    return datasets[4].read(1, window=win).astype(np.float32)


def _estimate_b8a_stretch_and_stats(
    datasets: list[rasterio.DatasetReader],
    source: GeoInputSource,
    norm_factor: float = NORM_V3,
) -> tuple[float, float, dict[str, float]]:
    """Compute exact B8A input statistics and 2%-98% percentile stretch using strip reads."""
    strip_h = 256
    sample_step = max(1, (source.height * source.width) // 500_000)
    samples: list[np.ndarray] = []

    b8a_min = float("inf")
    b8a_max = float("-inf")
    b8a_sum = 0.0
    total_px = source.width * source.height

    for y in range(0, source.height, strip_h):
        h = min(strip_h, source.height - y)
        raw = _read_b8a_window(datasets, source, 0, y, source.width, h)
        b8a_min = min(b8a_min, float(raw.min()))
        b8a_max = max(b8a_max, float(raw.max()))
        b8a_sum += float(raw.sum(dtype=np.float64))
        flat = np.clip(raw.ravel() / norm_factor, 0.0, 1.0)
        samples.append(flat[::sample_step] if sample_step > 1 else flat)

    joined = np.concatenate(samples)
    finite = joined[np.isfinite(joined)]
    if finite.size == 0:
        lo, hi = 0.0, 1.0
    else:
        lo = float(np.percentile(finite, 2.0))
        hi = float(np.percentile(finite, 98.0))
        if hi - lo < 1e-6:
            lo = float(finite.min())
            hi = float(finite.max())
            if hi - lo < 1e-6:
                hi = lo + 1e-3

    stats = {
        "input_b8a_min": round(b8a_min, 2),
        "input_b8a_max": round(b8a_max, 2),
        "input_b8a_mean": round(b8a_sum / max(total_px, 1), 2),
    }
    return lo, hi, stats


def _render_b8a_preview_file(
    datasets: list[rasterio.DatasetReader],
    source: GeoInputSource,
    lo: float,
    hi: float,
    out_png_path: Path,
    norm_factor: float = NORM_V3,
) -> Path:
    """Stream B8A strips to disk as a PNG preview image without loading all bands into memory."""
    scale = min(1.0, MAX_BROWSER_PREVIEW_DIM / max(source.width, source.height))
    prev_w = max(1, int(round(source.width * scale)))
    prev_h = max(1, int(round(source.height * scale)))

    if scale >= 1.0:
        buf = np.empty((source.height, source.width), dtype=np.uint8)
        strip_h = 256
        span = max(hi - lo, 1e-8)
        for y in range(0, source.height, strip_h):
            h = min(strip_h, source.height - y)
            raw = _read_b8a_window(datasets, source, 0, y, source.width, h)
            norm = np.clip(raw / norm_factor, 0.0, 1.0)
            buf[y : y + h] = (np.clip((norm - lo) / span, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        img = Image.fromarray(buf, mode="L")
    else:
        src_rows = np.linspace(0, source.height - 1, prev_h, dtype=np.int64)
        src_cols = np.linspace(0, source.width - 1, prev_w, dtype=np.int64)
        buf = np.empty((prev_h, prev_w), dtype=np.uint8)
        span = max(hi - lo, 1e-8)
        for idx, y in enumerate(src_rows):
            row = _read_b8a_window(datasets, source, 0, int(y), source.width, 1)[0, src_cols]
            norm = np.clip(row / norm_factor, 0.0, 1.0)
            buf[idx] = (np.clip((norm - lo) / span, 0.0, 1.0) * 255.0).round().astype(np.uint8)
        img = Image.fromarray(buf, mode="L")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    img.save(out_png_path, format="PNG", compress_level=1)
    _ARTIFACT_REGISTRY[out_png_path.name] = out_png_path
    return out_png_path


def get_job_output_path(job_id: str) -> Path | None:
    if job_id in _JOB_REGISTRY and _JOB_REGISTRY[job_id].exists():
        return _JOB_REGISTRY[job_id]
    candidate = OUTPUT_DIR / f"{job_id}_reconstructed_B8A.tif"
    if candidate.exists() and candidate.parent == OUTPUT_DIR:
        return candidate
    return None


def get_artifact_path(filename: str) -> Path | None:
    if "/" in filename or "\\" in filename or ".." in filename:
        return None
    if filename in _ARTIFACT_REGISTRY and _ARTIFACT_REGISTRY[filename].exists():
        return _ARTIFACT_REGISTRY[filename]
    candidate = OUTPUT_DIR / filename
    if candidate.exists() and candidate.parent == OUTPUT_DIR:
        return candidate
    return None


def preview_geotiff_source(source: GeoInputSource) -> dict[str, Any]:
    """Generate a memory-efficient preview of the uploaded low-resolution B8A band."""
    preview_id = uuid.uuid4().hex[:12]
    png_path = OUTPUT_DIR / f"{preview_id}_preview_original.png"

    with contextlib.ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(p)) for p in source.paths]
        lo, hi, _ = _estimate_b8a_stretch_and_stats(datasets, source, NORM_V3)
        _render_b8a_preview_file(datasets, source, lo, hi, png_path, NORM_V3)

    return {
        "original_b8a": f"/api/artifact/{png_path.name}",
        "geospatial": {
            "source_label": source.source_label,
            "crs": str(source.crs) if source.crs is not None else "Unspecified",
            "input_dimensions": [source.width, source.height],
            "output_dimensions": [source.width * 2, source.height * 2],
            "input_pixel_size": [round(abs(source.res[0]), 4), round(abs(source.res[1]), 4)],
            "bands_order": list(BANDS_5),
        },
    }


def run_geotiff_reconstruction(
    source: GeoInputSource,
    model_key: str = "v3",
    include_v2_comparison: bool = False,
) -> dict[str, Any]:
    """Run streaming overlapping sliding-window 2x CNN reconstruction and export georeferenced GeoTIFF."""
    if model_key not in ("v3", "v2"):
        raise ValueError("GeoTIFF 5-band reconstruction supports 'v3' (primary) or 'v2'.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex[:12]
    out_tif_path = OUTPUT_DIR / f"{job_id}_reconstructed_B8A.tif"
    orig_png_path = OUTPUT_DIR / f"{job_id}_original.png"
    recon_png_path = OUTPUT_DIR / f"{job_id}_reconstructed.png"

    tile_size = 32
    overlap = 8
    stride = tile_size - overlap
    batch_size = 64

    orig_w, orig_h = source.width, source.height
    out_w, out_h = orig_w * 2, orig_h * 2
    work_w = max(orig_w, tile_size)
    work_h = max(orig_h, tile_size)

    ys = _tile_starts(work_h, tile_size, stride)
    xs = _tile_starts(work_w, tile_size, stride)

    out_tile = tile_size * 2
    out_overlap = overlap * 2
    out_work_w = work_w * 2
    blend_win = _make_blend_window(out_tile, out_overlap)

    model = get_model(model_key)
    device = get_device()
    norm_factor = NORM_V3

    # Rolling row-strip accumulators (tiny constant height = 64 output rows)
    accum_strip = np.zeros((out_tile, out_work_w), dtype=np.float32)
    weight_strip = np.zeros((out_tile, out_work_w), dtype=np.float32)

    prev_scale = min(1.0, MAX_BROWSER_PREVIEW_DIM / max(out_w, out_h))
    prev_w = out_w if prev_scale >= 1.0 else max(1, int(round(out_w * prev_scale)))
    prev_h = out_h if prev_scale >= 1.0 else max(1, int(round(out_h * prev_scale)))
    recon_preview_buf = np.empty((prev_h, prev_w), dtype=np.uint8)
    prev_col_idx = None if prev_scale >= 1.0 else np.linspace(0, out_w - 1, prev_w, dtype=np.int64)

    out_transform = source.transform * Affine.scale(0.5, 0.5)
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": out_h,
        "width": out_w,
        "count": 1,
        "dtype": "float32",
        "transform": out_transform,
        "compress": "deflate",
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
    }
    if source.crs is not None:
        profile["crs"] = source.crs

    cnn_min = float("inf")
    cnn_max = float("-inf")
    cnn_sum = 0.0
    total_out_px = out_w * out_h
    total_tiles = len(ys) * len(xs)

    with contextlib.ExitStack() as stack:
        datasets = [stack.enter_context(rasterio.open(p)) for p in source.paths]
        lo, hi, input_stats = _estimate_b8a_stretch_and_stats(datasets, source, norm_factor)
        _render_b8a_preview_file(datasets, source, lo, hi, orig_png_path, norm_factor)
        span = max(hi - lo, 1e-8)

        dst = stack.enter_context(rasterio.open(out_tif_path, "w", **profile))
        dst.set_band_description(1, "Reconstructed B8A (2x Super-Resolution)")

        t0 = time.perf_counter()
        with torch.no_grad():
            for row_idx, y in enumerate(ys):
                read_h = min(tile_size, orig_h - y)
                raw_strip = _read_5band_window(datasets, source, 0, y, orig_w, read_h)
                if read_h < tile_size or orig_w < tile_size:
                    raw_strip = np.pad(
                        raw_strip,
                        ((0, 0), (0, max(0, tile_size - read_h)), (0, max(0, tile_size - orig_w))),
                        mode="edge",
                    )

                norm_strip = np.clip(raw_strip / norm_factor, 0.0, 2.0).astype(np.float32)

                for start in range(0, len(xs), batch_size):
                    x_batch = xs[start : start + batch_size]
                    batch_arr = np.stack(
                        [norm_strip[:, :, x : x + tile_size] for x in x_batch], axis=0
                    )
                    batch_tensor = torch.from_numpy(batch_arr).to(device)
                    preds = model(batch_tensor).squeeze(1).cpu().numpy()
                    for x, pred_tile in zip(x_batch, preds):
                        ox = x * 2
                        accum_strip[:, ox : ox + out_tile] += pred_tile * blend_win
                        weight_strip[:, ox : ox + out_tile] += blend_win

                oy_base = y * 2
                if row_idx + 1 < len(ys):
                    flush_h = ys[row_idx + 1] * 2 - oy_base
                else:
                    flush_h = out_h - oy_base

                if flush_h > 0:
                    w_slice = np.maximum(weight_strip[:flush_h, :out_w], 1e-8)
                    finalized = np.clip(accum_strip[:flush_h, :out_w] / w_slice, 0.0, 1.0)

                    cnn_min = min(cnn_min, float(finalized.min()))
                    cnn_max = max(cnn_max, float(finalized.max()))
                    cnn_sum += float(finalized.sum(dtype=np.float64))

                    dst.write(
                        (finalized * norm_factor).astype(np.float32),
                        1,
                        window=Window(0, oy_base, out_w, flush_h),
                    )

                    if prev_col_idx is None:
                        recon_preview_buf[oy_base : oy_base + flush_h] = (
                            (np.clip((finalized - lo) / span, 0.0, 1.0) * 255.0)
                            .round()
                            .astype(np.uint8)
                        )
                    else:
                        y_start_prev = int(np.ceil(oy_base * (prev_h - 1) / max(out_h - 1, 1)))
                        y_end_prev = int(
                            np.floor((oy_base + flush_h - 1) * (prev_h - 1) / max(out_h - 1, 1))
                        )
                        for py in range(max(0, y_start_prev), min(prev_h, y_end_prev + 1)):
                            src_y = int(round(py * (out_h - 1) / max(prev_h - 1, 1))) - oy_base
                            src_y = max(0, min(flush_h - 1, src_y))
                            row_vals = finalized[src_y, prev_col_idx]
                            recon_preview_buf[py] = (
                                (np.clip((row_vals - lo) / span, 0.0, 1.0) * 255.0)
                                .round()
                                .astype(np.uint8)
                            )

                rem = out_tile - flush_h
                if rem > 0:
                    accum_strip[:rem] = accum_strip[flush_h:]
                    weight_strip[:rem] = weight_strip[flush_h:]
                accum_strip[rem:] = 0.0
                weight_strip[rem:] = 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    Image.fromarray(recon_preview_buf, mode="L").save(
        recon_png_path, format="PNG", compress_level=1
    )

    _JOB_REGISTRY[job_id] = out_tif_path
    _ARTIFACT_REGISTRY[orig_png_path.name] = orig_png_path
    _ARTIFACT_REGISTRY[recon_png_path.name] = recon_png_path

    out_res = (round(abs(source.res[0]) / 2.0, 4), round(abs(source.res[1]) / 2.0, 4))

    return {
        "job_id": job_id,
        "download_url": f"/api/download/{job_id}",
        "output_filename": out_tif_path.name,
        "model_used": model_key,
        "model_label": MODEL_SPECS[model_key]["label"],
        "reference_available": False,
        "metrics_notice": (
            "PSNR, SSIM, and SRE are not computed for unreferenced uploaded GeoTIFFs because no "
            "ground-truth 2x high-resolution B8A reference image is available."
        ),
        "geospatial": {
            "source_label": source.source_label,
            "crs": str(source.crs) if source.crs is not None else "Unspecified",
            "input_dimensions": [orig_w, orig_h],
            "output_dimensions": [out_w, out_h],
            "input_pixel_size": [round(abs(source.res[0]), 4), round(abs(source.res[1]), 4)],
            "output_pixel_size": list(out_res),
            "bands_order": list(BANDS_5),
            "normalization_factor": norm_factor,
        },
        "inference": {
            "tile_size": tile_size,
            "overlap": overlap,
            "tile_count": total_tiles,
            "inference_ms": round(elapsed_ms, 2),
            "device": str(device),
            "streaming": True,
        },
        "statistics": {
            **input_stats,
            "cnn_output_min": round(cnn_min * norm_factor, 2),
            "cnn_output_max": round(cnn_max * norm_factor, 2),
            "cnn_output_mean": round((cnn_sum / max(total_out_px, 1)) * norm_factor, 2),
        },
        "previews": {
            "original_b8a": f"/api/artifact/{orig_png_path.name}",
            "cnn_reconstructed": f"/api/artifact/{recon_png_path.name}",
            "preview_dimensions": [prev_w, prev_h],
            "stretch_window": [round(lo, 5), round(hi, 5)],
        },
    }
