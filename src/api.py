"""FastAPI service for the document scanner.

Endpoints:
* ``GET /health`` — liveness check.
* ``GET /modes`` — the enhancement modes the scanner supports.
* ``POST /scan`` — upload a photo, get back the scanned image (base64 PNG)
  plus detection corners, confidence, quality metrics and warnings.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field

from docscan.enhance import MODES
from docscan.pipeline import encode_png, scan_bytes

app = FastAPI(
    title="OpenCV Document Scanner",
    description="Photograph a document, get back a flat, clean scan. Runs fully offline.",
    version="0.1.0",
)


class ScanResponse(BaseModel):
    detected: bool
    corners: list[list[float]] | None = Field(
        default=None, description="Document corners TL/TR/BR/BL in photo pixels"
    )
    confidence: float
    mode: str
    quality: dict
    warnings: list[str]
    image_png_base64: str
    image_format: str = "png"


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "opencv-document-scanner"}


@app.get("/modes")
def modes() -> dict:
    return {
        "modes": list(MODES),
        "default": "bw",
        "description": {
            "color": "Keep colour, fix lighting, sharpen.",
            "gray": "Grayscale with shadow removal.",
            "bw": "Black-and-white adaptive threshold, best for printed text.",
        },
    }


@app.post("/scan", response_model=ScanResponse)
async def scan(
    file: UploadFile = File(..., description="Photo of a document (PNG/JPEG/WebP)"),
    mode: str = Query("bw", description="Enhancement mode: color, gray or bw"),
):
    data = await file.read()
    try:
        result = scan_bytes(data, mode=mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ScanResponse(
        detected=result.detected,
        corners=result.corners.tolist() if result.corners is not None else None,
        confidence=result.confidence,
        mode=result.mode,
        quality=result.quality,
        warnings=result.warnings,
        image_png_base64=base64.b64encode(encode_png(result.image)).decode("ascii"),
    )
