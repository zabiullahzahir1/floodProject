# Flood Project

Lightweight FastAPI demo for flood detection/segmentation using pretrained DINOv2 model checkpoints.

## Summary

This repository contains a simple demo: an API (`app.py`) and a static frontend (`index.html`) to run a flood segmentation model on images. Model checkpoints and metadata are included in this folder.

## Contents

- `app.py` - FastAPI application (API endpoints).
- `index.html` - Minimal frontend for uploading images and viewing results.
- `dinov2_flood_checkpoint.pth`, `dinov2_flood_decoder.pth`, `dinov2_flood_meta.json` - model files.
- `requirements.txt` - Python dependencies.

## Prerequisites

- Python 3.10+ (use the included `myvenv` or create a new virtual environment)

## Setup

Windows example:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Or using the workspace virtualenv:

```powershell
& myvenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

Start the API (development):

```powershell
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Open the frontend in a browser: `index.html` or visit `http://localhost:8000` if the app serves static files.

## Data

Place input images in the appropriate folder or upload via the frontend. If using training/evaluation data, follow the repository's dataset layout.

## Model files

The following pretrained files are used by the demo and are large; keep them in this folder:

- `dinov2_flood_checkpoint.pth`
- `dinov2_flood_decoder.pth`
- `dinov2_flood_meta.json`

## Notes

- This is a demo repository for experimentation. Adapt the API, model loading, and preprocessing as needed for production.

## Contact

For questions, edit the project or open an issue in your local workflow.
