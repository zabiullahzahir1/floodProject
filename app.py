"""
Flood Area Segmentation — FastAPI Web App
Loads the trained DINOv2 decoder from a .pth file and serves predictions.

Run with:
    uvicorn app:app --host 0.0.0.0 --port 8000
"""

import io
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
IMG_SIZE   = 518
PATCH_GRID = IMG_SIZE // 14   # 37
EMBED_DIM  = 384
PTH_PATH   = Path("dinov2_flood_decoder.pth")   # place next to app.py
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# Model definition (must match training)
# ──────────────────────────────────────────────────────────────────────────────
class FloodDecoder(nn.Module):
    def __init__(self, embed_dim=EMBED_DIM, patch_grid=PATCH_GRID, out_size=IMG_SIZE):
        super().__init__()
        self.patch_grid = patch_grid
        self.out_size   = out_size
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),  nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),  nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),  nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
        )

    def forward(self, patch_tokens):
        B = patch_tokens.shape[0]
        x = patch_tokens.permute(0, 2, 1).reshape(B, -1, self.patch_grid, self.patch_grid)
        x = self.decoder(x)
        x = F.interpolate(x, size=(self.out_size, self.out_size),
                          mode="bilinear", align_corners=False)
        return x

# ──────────────────────────────────────────────────────────────────────────────
# Load models once at startup
# ──────────────────────────────────────────────────────────────────────────────
print(f"Loading models on {DEVICE} ...")

encoder = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
encoder = encoder.to(DEVICE).eval()
for p in encoder.parameters():
    p.requires_grad = False

decoder = FloodDecoder().to(DEVICE)
if not PTH_PATH.exists():
    raise FileNotFoundError(
        f"Model weights not found at '{PTH_PATH}'. "
        "Copy dinov2_flood_decoder.pth next to app.py."
    )
decoder.load_state_dict(torch.load(PTH_PATH, map_location=DEVICE))
decoder.eval()
print("✓ Models loaded.")

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(3, 1, 1)
STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(3, 1, 1)

def preprocess(image_bytes: bytes) -> torch.Tensor:
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image.")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    t   = torch.from_numpy(img).permute(2, 0, 1).float().to(DEVICE) / 255.0
    return ((t - MEAN) / STD).unsqueeze(0)


def predict(tensor: torch.Tensor):
    with torch.no_grad():
        feats       = encoder.forward_features(tensor)
        tokens      = feats["x_norm_patchtokens"]
        logits      = decoder(tokens)
        prob_map    = torch.sigmoid(logits).squeeze().cpu().numpy()   # [H, W] float
        binary_mask = (prob_map > 0.5).astype(np.uint8)
    return prob_map, binary_mask





def overlay_mask(image_bytes: bytes, binary_mask: np.ndarray) -> str:
    """Return base64 PNG of the original image with a blue flood overlay."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype(np.float32)

    overlay = img.copy()
    overlay[binary_mask == 1] = (
        overlay[binary_mask == 1] * 0.5 + np.array([0, 120, 255]) * 0.5
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)

    _, buf = cv2.imencode(".png", overlay_bgr)
    return base64.b64encode(buf.tobytes()).decode()


def mask_to_b64(binary_mask: np.ndarray) -> str:
    mask_img = (binary_mask * 255).astype(np.uint8)
    _, buf   = cv2.imencode(".png", mask_img)
    return base64.b64encode(buf.tobytes()).decode()
  
#mlflow to check versions of libraries used in training
version_info = {
    "torch": torch.__version__,
    "torchvision": torch.__version__,  # torchvision version should match torch
    "cv2": cv2.__version__,
    "numpy": np.__version__,
}


# ──────────────────────────────────────────────────────────────────────────────
# FastAPI app
# ──────────────────────────────────────────────────────────────────────────────
app = FastAPI(title="Flood Segmentation API", version="1.0")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


@app.get("/")
async def index():
  return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image.")

    image_bytes = await file.read()
    try:
        tensor               = preprocess(image_bytes)
        prob_map, binary_mask = predict(tensor)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    flood_pct     = float(binary_mask.mean() * 100)
    overlay_b64   = overlay_mask(image_bytes, binary_mask)
    mask_b64      = mask_to_b64(binary_mask)

    return JSONResponse({
        "flood_coverage_percent": round(flood_pct, 2),
        "overlay_image_base64":   overlay_b64,
        "mask_image_base64":      mask_b64,
    })


@app.get("/health")
async def health():
    print("Library versions:")
    for lib, ver in version_info.items():
        # Fixed the nested quotes here
        print(f"  {lib}: {ver}") 
    
    return JSONResponse({
        "status": "ok", 
        "device": str(DEVICE), 
        "libraries": version_info
    })


