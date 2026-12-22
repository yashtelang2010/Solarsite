"""SolarSite AI - building (rooftop) segmentation inference.

Model: U-Net with a ResNet34 encoder (segmentation-models-pytorch), binary output.

Typical use (Python):
    import solarsite_infer as si
    model, meta = si.load_model("solarsite_unet_resnet34_best.pt")
    mask, prob = si.predict_mask(model, "some_image.png", threshold=meta["threshold"])

Typical use (command line):
    python solarsite_infer.py --checkpoint solarsite_unet_resnet34_best.pt \
        --input images_dir --output predictions_dir --tta

Notes
-----
* Input must be an 8-bit RGB image (PNG/JPG, or an array). Export GeoTIFF/multi-band
  rasters to 8-bit RGB first.
* The model was trained on 256x256 tiles at an UNKNOWN ground resolution. For imagery
  with a different resolution (e.g. new cities), try `scale` (resize factor applied
  before inference) and compare results visually or against labels before trusting them.
* Outputs are in PIXELS. Converting pixels to square metres needs the ground sampling
  distance (metres per pixel) or georeferencing, which this module does not assume.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import segmentation_models_pytorch as smp

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


# ----------------------------------------------------------------------------- loading
def _torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # very old torch without weights_only
        return torch.load(path, map_location=map_location)


def load_model(checkpoint_path, device=None):
    """Load a checkpoint written by the training notebook.

    Returns (model, meta). `meta` holds the validation-tuned threshold and training config.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    ck = _torch_load(checkpoint_path, "cpu")
    cfg = ck.get("config", {})
    model = smp.Unet(
        encoder_name=cfg.get("encoder_name", "resnet34"),
        encoder_weights=None,  # weights come from the checkpoint
        in_channels=3,
        classes=1,
        activation=None,
    )
    model.load_state_dict(ck["model_state"])
    model.to(device).eval()
    meta = {
        "threshold": float(ck.get("threshold", 0.5)),
        "img_size": int(cfg.get("img_size", 256)),
        "epoch": ck.get("epoch"),
        "val_metrics": ck.get("val_metrics"),
        "config": cfg,
    }
    return model, meta


# ----------------------------------------------------------------------------- helpers
def to_rgb_uint8(image):
    """Accept a path, PIL image or ndarray; return a contiguous HxWx3 uint8 RGB array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as im:
            image = np.array(im.convert("RGB"))
    elif isinstance(image, Image.Image):
        image = np.array(image.convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3:
        raise ValueError(f"Expected HxW or HxWxC image, got shape {arr.shape}")
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] == 4:
        arr = arr[..., :3]
    elif arr.shape[2] != 3:
        raise ValueError(f"Expected 1, 3 or 4 channels, got {arr.shape[2]}")
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and arr.min() >= 0 and arr.max() <= 1.0:
            arr = (arr * 255.0).round().astype(np.uint8)
        else:
            raise ValueError(
                f"Unsupported dtype {arr.dtype}. Convert to 8-bit RGB first "
                "(uint8, or float in [0, 1])."
            )
    return np.ascontiguousarray(arr)


def _starts(n, tile, stride):
    if n <= tile:
        return [0]
    starts = list(range(0, n - tile + 1, stride))
    if starts[-1] != n - tile:
        starts.append(n - tile)
    return starts


def _window(tile, overlap):
    """2-D blending weights: small near tile borders, 1 in the centre."""
    if overlap <= 0:
        return torch.ones(tile, tile)
    idx = np.arange(tile)
    ramp = np.minimum(idx + 1, tile - idx).astype(np.float32)
    w1 = np.clip(ramp / float(overlap), 1e-3, 1.0)
    return torch.from_numpy(np.outer(w1, w1).astype(np.float32))


def _forward_prob(model, x, tta, use_amp):
    variants = [(False, False)] + ([(True, False), (False, True), (True, True)] if tta else [])
    outs = []
    amp_on = use_amp and x.device.type == "cuda"
    for flip_h, flip_v in variants:
        xi = x
        if flip_h:
            xi = xi.flip(-1)
        if flip_v:
            xi = xi.flip(-2)
        if amp_on:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(xi)
        else:
            logits = model(xi)
        p = torch.sigmoid(logits.float())
        if flip_v:
            p = p.flip(-2)
        if flip_h:
            p = p.flip(-1)
        outs.append(p)
    return torch.stack(outs, dim=0).mean(dim=0)


# ----------------------------------------------------------------------------- inference
@torch.inference_mode()
def predict_mask(model, image, threshold=0.5, tile_size=256, overlap=64, scale=1.0,
                 tta=False, batch_size=8, use_amp=True):
    """Predict a binary building mask for one image of any size.

    Args:
        model: model from `load_model` (already on its device, eval mode).
        image: path, PIL image or ndarray (8-bit RGB).
        threshold: probability threshold for the binary mask.
        tile_size: tile edge in pixels (multiple of 32). 256 matches training.
        overlap: overlap between neighbouring tiles in pixels (0 <= overlap < tile_size).
        scale: resize factor applied before inference (e.g. 0.5 for finer-resolution
               imagery); probabilities are resized back to the input size.
        tta: average predictions over horizontal/vertical flips (4x slower).

    Returns:
        mask (HxW uint8, values 0/1) and prob (HxW float32) at the ORIGINAL image size.
    """
    if tile_size % 32 != 0:
        raise ValueError("tile_size must be a multiple of 32")
    if not (0 <= overlap < tile_size):
        raise ValueError("overlap must satisfy 0 <= overlap < tile_size")
    if scale <= 0:
        raise ValueError("scale must be > 0")

    model.eval()
    device = next(model.parameters()).device
    img = to_rgb_uint8(image)
    h0, w0 = img.shape[:2]
    if scale != 1.0:
        new_w, new_h = max(1, int(round(w0 * scale))), max(1, int(round(h0 * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        img = cv2.resize(img, (new_w, new_h), interpolation=interp)
    h, w = img.shape[:2]

    pad_h, pad_w = max(0, tile_size - h), max(0, tile_size - w)
    if pad_h or pad_w:
        img = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    hp, wp = img.shape[:2]

    stride = tile_size - overlap
    coords = [(y, x) for y in _starts(hp, tile_size, stride) for x in _starts(wp, tile_size, stride)]
    weight = _window(tile_size, overlap)
    prob_acc = torch.zeros(hp, wp, dtype=torch.float32)
    w_acc = torch.zeros(hp, wp, dtype=torch.float32)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    for i in range(0, len(coords), batch_size):
        chunk = coords[i:i + batch_size]
        batch = np.stack([img[y:y + tile_size, x:x + tile_size] for y, x in chunk])
        t = torch.from_numpy(batch).to(device).permute(0, 3, 1, 2).float() / 255.0
        t = (t - mean) / std
        p = _forward_prob(model, t, tta, use_amp)[:, 0].cpu()
        for (y, x), pi in zip(chunk, p):
            prob_acc[y:y + tile_size, x:x + tile_size] += pi * weight
            w_acc[y:y + tile_size, x:x + tile_size] += weight

    prob = (prob_acc / w_acc)[:h, :w]
    if scale != 1.0:
        prob = F.interpolate(prob[None, None], size=(h0, w0), mode="bilinear", align_corners=False)[0, 0]
    prob = prob.numpy().astype(np.float32)
    mask = (prob >= float(threshold)).astype(np.uint8)
    return mask, prob


def overlay_mask(image, mask, color=(255, 0, 0), alpha=0.45, outline=True):
    """Blend a binary mask onto an RGB image; optionally draw its outline in white."""
    img = to_rgb_uint8(image).copy()
    m = mask.astype(bool)
    colour = np.array(color, dtype=np.float32)
    img[m] = ((1 - alpha) * img[m].astype(np.float32) + alpha * colour).astype(np.uint8)
    if outline:
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, (255, 255, 255), 1)
    return img


def building_pixel_stats(mask):
    """Pixel-level statistics only. NOT square metres (no scale/georeferencing is assumed)."""
    mask = mask.astype(np.uint8)
    n_comp, _ = cv2.connectedComponents(mask, connectivity=8)
    return {
        "building_pixels": int(mask.sum()),
        "image_pixels": int(mask.size),
        "building_fraction": float(mask.mean()),
        "n_building_components": int(n_comp - 1),
    }


# ----------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="SolarSite AI building segmentation inference")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--input", required=True, help="image file or directory of images")
    ap.add_argument("--output", required=True, help="output directory")
    ap.add_argument("--threshold", type=float, default=None, help="default: threshold stored in checkpoint")
    ap.add_argument("--tile-size", type=int, default=256)
    ap.add_argument("--overlap", type=int, default=64)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tta", action="store_true")
    args = ap.parse_args()

    model, meta = load_model(args.checkpoint)
    thr = meta["threshold"] if args.threshold is None else args.threshold
    src = Path(args.input)
    files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS) if src.is_dir() else [src]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for f in files:
        img = to_rgb_uint8(f)
        mask, _ = predict_mask(model, img, threshold=thr, tile_size=args.tile_size, overlap=args.overlap,
                               scale=args.scale, tta=args.tta, batch_size=args.batch_size)
        Image.fromarray(mask * 255).save(out / f"{f.stem}_mask.png")
        Image.fromarray(overlay_mask(img, mask)).save(out / f"{f.stem}_overlay.png")
        report[f.name] = building_pixel_stats(mask)
        print(f"{f.name}: {report[f.name]}")
    (out / "pixel_stats.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
