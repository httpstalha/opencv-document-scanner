# OpenCV Document Scanner

Turn a phone photo of a document into a flat, clean scan — offline, with no API keys and no paid service. Photograph a CNIC, a utility bill, a certificate or an admission form and get back a straightened, shadow-free scan you can submit or print.

## The problem

In Pakistan, almost every official process — university admission, a job application, a bank account, a SIM verification — asks for a scanned copy of a document. Most people do not own a flatbed scanner, so they photograph the paper instead. The photo comes out skewed, with shadows, uneven light and a tilted page, and offices reject it or the text is unreadable. Paid scanner apps upload your CNIC and certificates to someone else's server.

This project does the whole job locally with OpenCV:

- **Finds the page** — Canny edges + contour analysis locate the document's four corners, even at an angle.
- **Flattens it** — a perspective transform warps the page to a straight top-down view.
- **Cleans it up** — shadow removal flattens uneven light, then the scan is rendered in colour, grayscale, or black-and-white adaptive threshold (the classic flatbed look, best for printed text).
- **Fails gracefully** — if no page edges are found, the whole photo is enhanced as-is and the result says so, instead of crashing.

## Contents

- [Features](#features)
- [Quickstart](#quickstart)
- [How it works](#how-it-works)
- [API](#api)
- [CLI](#cli)
- [Evaluation](#evaluation)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Author](#author)

## Features

| Feature | Detail |
| --- | --- |
| Corner detection | Canny edges + largest quadrilateral contour, auto thresholds from image median |
| Perspective correction | Four-point warp, output size follows the page's own proportions |
| 3 scan styles | `color`, `gray`, `bw` (adaptive threshold) |
| Shadow removal | Background illumination estimated and divided out |
| Quality metrics | Detection confidence, input/output sharpness and brightness |
| FastAPI service | `/scan`, `/health`, `/modes` — returns the scan as base64 PNG |
| Streamlit dashboard | Upload a photo, compare original vs scan, download the PNG |
| CLI | `scan`, `batch` (a whole folder), `demo` (generate a sample photo) |
| Offline evaluation | 30 synthetic photos with known ground-truth corners |
| Docker | `Dockerfile` + `docker-compose.yml` (API on 8000, UI on 8501) |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Try it without a real photo: generate a synthetic one and scan it
python -m src.cli demo            # writes data/demo_photo.png and data/demo_scan.png

# Scan your own photo
python -m src.cli scan photo.jpg --output scan.png --mode bw

# Scan a whole folder of photos
python -m src.cli batch photos/ --output-dir scans/ --mode bw

# API
uvicorn src.api:app --reload            # http://127.0.0.1:8000/docs

# Dashboard
streamlit run app.py                    # http://localhost:8501
```

## How it works

```
photo ──► resize to 500px tall ──► grayscale ──► Gaussian blur ──► Canny edges
        ──► contours by area ──► largest 4-point contour = page corners
        ──► perspective warp to a flat rectangle
        ──► shadow removal ──► mode enhancement (color / gray / bw)
        ──► scanned image + confidence + quality metrics
```

Detection confidence is the page contour's area as a share of the photo — a page that fills the frame scores high. If the largest quadrilateral covers less than 5% of the photo it is rejected as noise, and if nothing qualifies the pipeline falls back to enhancing the full photo.

## API

| Endpoint | Description |
| --- | --- |
| `GET /health` | Liveness check |
| `GET /modes` | Supported scan styles and the default |
| `POST /scan?mode=bw` | Multipart photo upload; returns the scan as base64 PNG plus `detected`, `corners` (TL/TR/BR/BL in photo pixels), `confidence`, `quality` and `warnings` |

```bash
curl -X POST "http://127.0.0.1:8000/scan?mode=bw" \
  -F "file=@photo.jpg"
```

## CLI

```bash
python -m src.cli scan photo.jpg --output scan.png --mode gray
python -m src.cli batch photos/ --output-dir scans/
python -m src.cli demo --output-dir data/
```

## Evaluation

`eval/run_eval.py` generates 30 synthetic document photos with known ground-truth corners (random perspective, shadow, noise and blur) and measures the pipeline against them. Results are written to `eval/results.json`.

| Metric | Value |
| --- | --- |
| Detection rate | 30/30 (1.0) |
| Mean corner error | 0.0039 of the image diagonal |
| Max corner error | 0.005 of the image diagonal |

Corner error is the mean distance between the detected corners and the true corners, as a share of the photo's diagonal — under 0.5% on average.

## Project structure

```
.
├── app.py                  # Streamlit dashboard
├── src/
│   ├── api.py              # FastAPI service
│   ├── cli.py              # scan / batch / demo commands
│   └── docscan/
│       ├── detect.py       # corner detection (Canny + contours)
│       ├── transform.py    # four-point perspective warp
│       ├── enhance.py      # shadow removal, gray/bw/color modes
│       ├── pipeline.py     # end-to-end scan + quality metrics
│       └── synth.py        # synthetic document photos (tests + eval)
├── tests/                  # detection, warp, enhancement, API, CLI
├── eval/run_eval.py        # offline evaluation on 30 synthetic photos
├── scripts/generate_sample_images.py
└── data/                   # generated demo photos/scans (not committed)
```

## Configuration

Copy `.env.example` to `.env` to change the defaults:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOCSCAN_DATA_DIR` | `data` | Folder for generated demo photos |
| `DOCSCAN_API_PORT` | `8000` | FastAPI port |
| `DOCSCAN_UI_PORT` | `8501` | Streamlit port |
| `DOCSCAN_DEFAULT_MODE` | `bw` | Default scan style |

## Author

Muhammad Talha Mazhar — building AI & automation projects with Python.
