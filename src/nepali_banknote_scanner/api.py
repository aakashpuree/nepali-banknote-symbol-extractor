"""FastAPI application: offline local web UI and JSON API."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import __version__
from .models import resolve_device
from .pipeline import ALLOWED_SUFFIXES, MAX_UPLOAD_BYTES, decode_image_bytes, get_scanner, scan_array

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _origins() -> list[str]:
    value = os.environ.get("ALLOWED_ORIGINS", "*")
    return [origin.strip() for origin in value.split(",") if origin.strip()]


app = FastAPI(
    title="Nepali Banknote Reader",
    version=__version__,
    description="Offline verification and 6-digit Devanagari serial reader for Nepali banknotes.",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        return HTMLResponse("<h1>Nepali Banknote Reader</h1><p>UI file missing.</p>", status_code=500)
    return HTMLResponse(page.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/health")
@app.get("/api/health")
def health() -> dict[str, object]:
    from .models import DIGIT_CLASSIFIER_FILE, DIGIT_DETECTOR_FILE, NOTE_CLASSIFIER_FILE, models_dir, require_model_file

    models = {}
    for key, fname in (
        ("note_classifier", NOTE_CLASSIFIER_FILE),
        ("digit_detector", DIGIT_DETECTOR_FILE),
        ("digit_classifier", DIGIT_CLASSIFIER_FILE),
    ):
        try:
            require_model_file(fname)
            models[key] = True
        except FileNotFoundError:
            models[key] = False
    device = resolve_device()
    ready = models["note_classifier"] and models["digit_detector"]
    return {
        "status": "ok" if ready else "models_missing",
        "version": __version__,
        "device": device,
        "models_dir": str(models_dir()),
        "models": models,
        "offline": True,
    }


async def _scan_upload(image: UploadFile, include_annotated: bool) -> JSONResponse:
    suffix = Path(image.filename or "upload").suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only JPEG, PNG, WEBP and BMP images are accepted.")
    content = await image.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 15 MB upload limit.")
    if not content:
        raise HTTPException(status_code=422, detail="Image is empty.")
    try:
        array = decode_image_bytes(content)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    try:
        scanner = get_scanner()
        result = scan_array(array, filename=image.filename or "upload", include_annotated=include_annotated, scanner=scanner)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return JSONResponse(result)


@app.post("/scan")
async def scan(image: UploadFile = File(...), include_annotated: bool = Query(False)) -> JSONResponse:
    """Scan an uploaded banknote image (multipart field name: ``image``)."""
    return await _scan_upload(image, include_annotated)


@app.post("/api/scan")
async def api_scan(image: UploadFile = File(...), include_annotated: bool = Query(False)) -> JSONResponse:
    return await _scan_upload(image, include_annotated)
