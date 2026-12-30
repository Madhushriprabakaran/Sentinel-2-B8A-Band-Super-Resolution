"""FastAPI server for the Sentinel-2 B8A Band Super-Resolution dashboard."""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from dashboard.evaluation import (
    compute_validation_benchmark,
    get_dataset_manifest_summary,
    get_validation_patch_detail,
)
from dashboard.inference import (
    BANDS_5,
    GeoInputSource,
    get_artifact_path,
    get_device,
    get_job_output_path,
    get_model,
    get_models_status,
    load_workspace_aligned_sample,
    open_five_band_geotiffs,
    open_stacked_geotiff,
    preview_geotiff_source,
    run_geotiff_reconstruction,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_model("v3")
    compute_validation_benchmark()
    yield


app = FastAPI(
    title="Sentinel-2 B8A Band Super-Resolution",
    description="AI-Based Satellite Image Reconstruction for Sentinel-2 Band 8A",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/api/health")
def api_health():
    return {
        "status": "ok",
        "device": str(get_device()),
        "models": get_models_status(),
    }


@app.get("/api/overview")
def api_overview():
    benchmark = compute_validation_benchmark()
    manifest = get_dataset_manifest_summary()
    return {
        "project": {
            "title": "Sentinel-2 B8A Band Super-Resolution",
            "primary_model": "v3",
            "required_bands": list(BANDS_5),
            "normalization_factor": 30000,
            "scale_factor": 2,
            "tiling": {"tile_size": 32, "overlap": 8, "blending": "2D cosine feathering"},
        },
        "models": get_models_status(),
        "validation_summary": benchmark["summary"],
        "manifest": manifest,
    }


@app.get("/api/validation/patches")
def api_validation_patches():
    return compute_validation_benchmark()


@app.get("/api/validation/reconstruct/{val_index}")
def api_validation_reconstruct(val_index: int):
    try:
        return get_validation_patch_detail(val_index)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


async def _spool_upload(upload: UploadFile, target_path: Path) -> int:
    total = 0
    with open(target_path, "wb") as out_f:
        while True:
            chunk = await upload.read(UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            out_f.write(chunk)
            total += len(chunk)
    return total


async def _spool_and_open_source(
    tmp_dir: Path,
    upload_mode: str,
    stacked_file: UploadFile | None,
    b02_file: UploadFile | None,
    b03_file: UploadFile | None,
    b04_file: UploadFile | None,
    b08_file: UploadFile | None,
    b8a_file: UploadFile | None,
) -> GeoInputSource:
    if upload_mode == "stacked":
        if stacked_file is None or not stacked_file.filename:
            raise ValueError(
                "No GeoTIFF file was uploaded. Select a 5-band GeoTIFF ordered [B02, B03, B04, B08, B8A]."
            )
        dest = tmp_dir / "stacked.tif"
        size = await _spool_upload(stacked_file, dest)
        if size == 0:
            raise ValueError(f"Uploaded file '{stacked_file.filename}' is empty.")
        return open_stacked_geotiff(dest, stacked_file.filename)

    if upload_mode == "separate":
        band_uploads = {
            "B02": b02_file,
            "B03": b03_file,
            "B04": b04_file,
            "B08": b08_file,
            "B8A": b8a_file,
        }
        provided: dict[str, tuple[Path, str]] = {}
        for band, up in band_uploads.items():
            if up is not None and up.filename:
                dest = tmp_dir / f"{band}.tif"
                size = await _spool_upload(up, dest)
                if size == 0:
                    raise ValueError(f"Uploaded file for band {band} ('{up.filename}') is empty.")
                provided[band] = (dest, up.filename)
        return open_five_band_geotiffs(provided)

    raise ValueError(f"Unsupported upload_mode '{upload_mode}'. Expected 'stacked' or 'separate'.")


@app.post("/api/preview")
async def api_preview(
    upload_mode: Annotated[str, Form()] = "stacked",
    stacked_file: UploadFile | None = File(default=None),
    b02_file: UploadFile | None = File(default=None),
    b03_file: UploadFile | None = File(default=None),
    b04_file: UploadFile | None = File(default=None),
    b08_file: UploadFile | None = File(default=None),
    b8a_file: UploadFile | None = File(default=None),
):
    tmp_dir = Path(tempfile.mkdtemp(prefix="b8a_prev_"))
    try:
        source = await _spool_and_open_source(
            tmp_dir, upload_mode, stacked_file, b02_file, b03_file, b04_file, b08_file, b8a_file
        )
        return preview_geotiff_source(source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Preview failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/reconstruct")
async def api_reconstruct(
    model_key: Annotated[str, Form()] = "v3",
    include_v2: Annotated[bool, Form()] = False,
    upload_mode: Annotated[str, Form()] = "stacked",
    stacked_file: UploadFile | None = File(default=None),
    b02_file: UploadFile | None = File(default=None),
    b03_file: UploadFile | None = File(default=None),
    b04_file: UploadFile | None = File(default=None),
    b08_file: UploadFile | None = File(default=None),
    b8a_file: UploadFile | None = File(default=None),
):
    if model_key not in ("v3", "v2"):
        raise HTTPException(
            status_code=400,
            detail="GeoTIFF reconstruction supports 'v3' (primary) or 'v2' (5-band comparison).",
        )

    tmp_dir = Path(tempfile.mkdtemp(prefix="b8a_rec_"))
    try:
        source = await _spool_and_open_source(
            tmp_dir, upload_mode, stacked_file, b02_file, b03_file, b04_file, b08_file, b8a_file
        )
        return run_geotiff_reconstruction(
            source,
            model_key=model_key,
            include_v2_comparison=include_v2,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Reconstruction failed: {exc}") from exc
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.post("/api/reconstruct/sample")
def api_reconstruct_sample(
    model_key: Annotated[str, Form()] = "v3",
    include_v2: Annotated[bool, Form()] = False,
):
    if model_key not in ("v3", "v2"):
        raise HTTPException(status_code=400, detail="Sample reconstruction supports 'v3' or 'v2'.")
    try:
        source = load_workspace_aligned_sample(crop_size=256)
        return run_geotiff_reconstruction(
            source,
            model_key=model_key,
            include_v2_comparison=include_v2,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sample reconstruction failed: {exc}") from exc


@app.get("/api/artifact/{filename}")
def api_artifact(filename: str):
    path = get_artifact_path(filename)
    if path is None:
        raise HTTPException(status_code=404, detail="Preview artifact not found.")
    return FileResponse(path=path, media_type="image/png")


@app.get("/api/download/{job_id}")
def api_download(job_id: str):
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(status_code=400, detail="Invalid job identifier.")
    path = get_job_output_path(job_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Reconstructed GeoTIFF not found or expired.")
    return FileResponse(
        path=path,
        media_type="image/tiff",
        filename=f"sentinel2_b8a_2x_{job_id}.tif",
    )


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("dashboard.server:app", host="0.0.0.0", port=port)
