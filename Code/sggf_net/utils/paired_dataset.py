"""
Paired RGB-Thermal Dataset for FusionYOLOv11 training.

Supports two data sources:
  1. DroneRGBT: paired RGB + thermal images in separate dirs
  2. HIT-UAV: thermal only (thermal image duplicated for RGB branch)

YOLO label format: class_id x_center y_center width height (normalized)
Labels are converted internally to 1-indexed (1=Person, 2=Vehicle) xyxy format
for compatibility with YOLOv11Loss / assign_targets_to_predictions.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF

# ──────────────────────────────────────────────────────────────────────────────
# Low-level image helpers
# ──────────────────────────────────────────────────────────────────────────────

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def _is_image(fname):
    return os.path.splitext(fname)[1].lower() in IMAGE_EXTENSIONS


def _apply_clahe(img_np_gray):
    """Apply CLAHE to a single-channel uint8 numpy array. Returns same shape."""
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(img_np_gray)
    except ImportError:
        # Fallback: simple histogram equalization via PIL
        pil = Image.fromarray(img_np_gray)
        pil = pil.point(lambda p: p)  # no-op, PIL has no built-in CLAHE
        return np.array(pil)


def _clahe_on_rgb(img_np):
    """Convert RGB->YCrCb, apply CLAHE on Y channel, convert back to RGB."""
    try:
        import cv2
        ycrcb = cv2.cvtColor(img_np, cv2.COLOR_RGB2YCrCb)
        ycrcb[:, :, 0] = _apply_clahe(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)
    except ImportError:
        return img_np  # cv2 not available — return unchanged


def _letterbox(img_np, target_size, fill=114):
    """
    Resize image to target_size with letterbox padding (preserves aspect ratio).

    Args:
        img_np: HxWxC or HxW uint8 numpy array
        target_size: int — square output size
        fill: int — padding pixel value

    Returns:
        padded: (target_size, target_size, C) or (target_size, target_size) array
        scale: float — resize scale applied
        pad_w: int — pixels padded on left (right gets the rest)
        pad_h: int — pixels padded on top (bottom gets the rest)
    """
    h, w = img_np.shape[:2]
    scale = min(target_size / h, target_size / w)
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    pil = Image.fromarray(img_np)
    pil = pil.resize((new_w, new_h), Image.BILINEAR)
    img_resized = np.array(pil)

    pad_h = (target_size - new_h) // 2
    pad_w = (target_size - new_w) // 2

    if img_np.ndim == 3:
        C = img_np.shape[2]
        canvas = np.full((target_size, target_size, C), fill, dtype=np.uint8)
        canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = img_resized
    else:
        canvas = np.full((target_size, target_size), fill, dtype=np.uint8)
        canvas[pad_h:pad_h + new_h, pad_w:pad_w + new_w] = img_resized

    return canvas, scale, pad_w, pad_h


def _adjust_boxes_letterbox(boxes_xyxy, scale, pad_w, pad_h):
    """Adjust xyxy absolute boxes for letterbox resize."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy
    b = boxes_xyxy.clone()
    b[:, 0] = b[:, 0] * scale + pad_w
    b[:, 1] = b[:, 1] * scale + pad_h
    b[:, 2] = b[:, 2] * scale + pad_w
    b[:, 3] = b[:, 3] * scale + pad_h
    return b


def _to_tensor_norm(img_np):
    """uint8 HxWxC -> float32 CHW tensor, ImageNet-normalised."""
    t = torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0
    return TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)


# ──────────────────────────────────────────────────────────────────────────────
# YOLO label parsing
# ──────────────────────────────────────────────────────────────────────────────

def _parse_yolo_label(label_path, img_w, img_h):
    """
    Parse a YOLO-format .txt label file.

    Returns:
        boxes:  (N, 4) float32 tensor in xyxy absolute pixel coords
        labels: (N,)   int64  tensor, 1-indexed (0=Person → 1, 1=Vehicle → 2)
    """
    boxes = []
    labels = []

    if not os.path.exists(label_path):
        return (
            torch.zeros((0, 4), dtype=torch.float32),
            torch.zeros((0,), dtype=torch.int64),
        )

    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls  = int(parts[0])
                cx_n = float(parts[1])
                cy_n = float(parts[2])
                w_n  = float(parts[3])
                h_n  = float(parts[4])
            except ValueError:
                continue

            cx = cx_n * img_w
            cy = cy_n * img_h
            bw = w_n  * img_w
            bh = h_n  * img_h
            x1, y1 = cx - bw / 2, cy - bh / 2
            x2, y2 = cx + bw / 2, cy + bh / 2

            # Clamp to image bounds
            x1 = max(0.0, x1);  y1 = max(0.0, y1)
            x2 = min(float(img_w), x2);  y2 = min(float(img_h), y2)

            if x2 <= x1 or y2 <= y1:
                continue

            boxes.append([x1, y1, x2, y2])
            labels.append(cls + 1)   # 0-indexed YOLO → 1-indexed model labels

    if boxes:
        return (
            torch.tensor(boxes,  dtype=torch.float32),
            torch.tensor(labels, dtype=torch.int64),
        )
    return (
        torch.zeros((0, 4), dtype=torch.float32),
        torch.zeros((0,),   dtype=torch.int64),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Mosaic augmentation helper
# ──────────────────────────────────────────────────────────────────────────────

def _mosaic_4(samples, img_size):
    """
    Create a 4-image mosaic.

    Args:
        samples: list of 4 tuples (rgb_np, thm_np, boxes_xyxy, labels)
                 boxes are in the coordinate space of each original image (post-letterbox).
        img_size: output canvas size (square)

    Returns:
        rgb_mosaic, thm_mosaic: (img_size, img_size, 3) uint8 numpy arrays
        mosaic_boxes: (N, 4) float tensor xyxy in mosaic coords
        mosaic_labels: (N,) int64 tensor
    """
    half = img_size // 2
    cx = half
    cy = half

    rgb_canvas = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
    thm_canvas = np.full((img_size, img_size, 3), 114, dtype=np.uint8)
    all_boxes  = []
    all_labels = []

    for i, (rgb, thm, boxes, labels) in enumerate(samples):
        # Each sample is already letterboxed to img_size; we place a (half x half) crop
        # from a random corner of each sample.
        h, w = rgb.shape[:2]
        # Source crop coordinates (we pick a random half-size window)
        src_x = random.randint(0, max(0, w - half))
        src_y = random.randint(0, max(0, h - half))
        src_x2 = min(src_x + half, w)
        src_y2 = min(src_y + half, h)

        crop_h = src_y2 - src_y
        crop_w = src_x2 - src_x

        # Destination placement
        if i == 0:   dst_x, dst_y = 0,    0
        elif i == 1: dst_x, dst_y = cx,   0
        elif i == 2: dst_x, dst_y = 0,    cy
        else:        dst_x, dst_y = cx,   cy

        dst_x2 = dst_x + crop_w
        dst_y2 = dst_y + crop_h

        rgb_canvas[dst_y:dst_y2, dst_x:dst_x2] = rgb[src_y:src_y2, src_x:src_x2]
        thm_canvas[dst_y:dst_y2, dst_x:dst_x2] = thm[src_y:src_y2, src_x:src_x2]

        if boxes is not None and len(boxes) > 0:
            b = boxes.clone()
            # Shift from source crop to destination
            b[:, 0] = (b[:, 0] - src_x + dst_x).clamp(dst_x, dst_x2)
            b[:, 1] = (b[:, 1] - src_y + dst_y).clamp(dst_y, dst_y2)
            b[:, 2] = (b[:, 2] - src_x + dst_x).clamp(dst_x, dst_x2)
            b[:, 3] = (b[:, 3] - src_y + dst_y).clamp(dst_y, dst_y2)
            # Filter degenerate boxes
            valid = (b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)
            if valid.any():
                all_boxes.append(b[valid])
                all_labels.append(labels[valid])

    mosaic_boxes  = torch.cat(all_boxes,  dim=0) if all_boxes  else torch.zeros((0, 4), dtype=torch.float32)
    mosaic_labels = torch.cat(all_labels, dim=0) if all_labels else torch.zeros((0,),   dtype=torch.int64)

    return rgb_canvas, thm_canvas, mosaic_boxes, mosaic_labels


# ──────────────────────────────────────────────────────────────────────────────
# Main Dataset class
# ──────────────────────────────────────────────────────────────────────────────

class PairedRGBThermalDataset(Dataset):
    """
    Loads paired RGB + Thermal images with YOLO format labels.

    Supports three data sources:
    1. DroneRGBT: paired RGB + thermal images in separate dirs
    2. HIT-UAV: thermal only (thermal image duplicated for RGB branch)

    YOLO label format: class_id x_center y_center width height (normalized)

    Args:
        rgb_dirs:     list of directories containing RGB images
        thermal_dirs: list of directories containing thermal images
        label_dirs:   list of directories containing .txt label files
        img_size:     square output size after letterbox padding
        augment:      apply training augmentations (flip, HSV, mosaic)
        mosaic_prob:  probability of applying 4-image mosaic per sample
        hsv_h:        HSV hue jitter strength (RGB only)
        hsv_s:        HSV saturation jitter strength (RGB only)
        hsv_v:        HSV value/brightness jitter strength (RGB only)
    """

    def __init__(
        self,
        rgb_dirs,
        thermal_dirs,
        label_dirs,
        img_size=640,
        augment=False,
        mosaic_prob=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
    ):
        assert len(rgb_dirs) == len(thermal_dirs) == len(label_dirs), (
            "rgb_dirs, thermal_dirs, and label_dirs must have the same length"
        )

        self.img_size    = img_size
        self.augment     = augment
        self.mosaic_prob = mosaic_prob
        self.hsv_h       = hsv_h
        self.hsv_s       = hsv_s
        self.hsv_v       = hsv_v

        # Build index: list of (rgb_path, thermal_path, label_path, is_thermal_only)
        self.samples = []

        for rgb_dir, thm_dir, lbl_dir in zip(rgb_dirs, thermal_dirs, label_dirs):
            is_thermal_only = (os.path.abspath(rgb_dir) == os.path.abspath(thm_dir))

            # Collect images from thermal dir (canonical source)
            if not os.path.isdir(thm_dir):
                continue

            for fname in sorted(os.listdir(thm_dir)):
                if not _is_image(fname):
                    continue

                stem    = os.path.splitext(fname)[0]
                thm_path = os.path.join(thm_dir, fname)
                lbl_path = os.path.join(lbl_dir, stem + '.txt')

                if is_thermal_only:
                    rgb_path = thm_path   # duplicate
                else:
                    # Try to find matching RGB image (same stem, possibly different ext)
                    rgb_path = None
                    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                        candidate = os.path.join(rgb_dir, stem + ext)
                        if os.path.exists(candidate):
                            rgb_path = candidate
                            break
                    if rgb_path is None:
                        # RGB not found — skip or fall back to thermal
                        rgb_path = thm_path

                self.samples.append((rgb_path, thm_path, lbl_path, is_thermal_only))

        if len(self.samples) == 0:
            raise ValueError(
                "No images found. Check that rgb_dirs/thermal_dirs/label_dirs are correct."
            )

    # ─────────────────────────────────────────────────────────────────────────
    def __len__(self):
        return len(self.samples)

    # ─────────────────────────────────────────────────────────────────────────
    def _load_sample(self, idx):
        """
        Load and preprocess one sample (no mosaic).

        Returns:
            rgb_np:   (img_size, img_size, 3) uint8
            thm_np:   (img_size, img_size, 3) uint8  (CLAHE applied)
            boxes:    (N, 4) float32 xyxy in letterboxed space
            labels:   (N,)   int64
        """
        rgb_path, thm_path, lbl_path, is_thermal_only = self.samples[idx]

        # ---- Load RGB ----
        rgb_pil = Image.open(rgb_path).convert('RGB')
        rgb_np  = np.array(rgb_pil)

        # ---- Load Thermal ----
        thm_pil = Image.open(thm_path)
        if thm_pil.mode != 'RGB':
            thm_pil = thm_pil.convert('RGB')
        thm_np = np.array(thm_pil)

        # ---- Apply CLAHE to thermal ----
        thm_np = _clahe_on_rgb(thm_np)

        # ---- Parse labels (before letterbox, coordinates in original image space) ----
        orig_h, orig_w = thm_np.shape[:2]
        boxes, labels = _parse_yolo_label(lbl_path, orig_w, orig_h)

        # ---- Letterbox both images (same padding) ----
        rgb_lb, scale, pad_w, pad_h = _letterbox(rgb_np,  self.img_size)
        thm_lb, _,     _,     _     = _letterbox(thm_np,  self.img_size)

        # ---- Adjust boxes ----
        boxes = _adjust_boxes_letterbox(boxes, scale, pad_w, pad_h)

        return rgb_lb, thm_lb, boxes, labels

    # ─────────────────────────────────────────────────────────────────────────
    def _augment(self, rgb_np, thm_np, boxes, labels):
        """Apply training augmentations. Returns same types."""

        # 1. Horizontal flip (same decision for both modalities)
        if random.random() < 0.5:
            rgb_np = np.ascontiguousarray(rgb_np[:, ::-1, :])
            thm_np = np.ascontiguousarray(thm_np[:, ::-1, :])
            if len(boxes):
                w = self.img_size
                b = boxes.clone()
                b[:, 0], b[:, 2] = w - boxes[:, 2], w - boxes[:, 0]
                boxes = b

        # 2. HSV jitter on RGB only
        if self.hsv_h > 0 or self.hsv_s > 0 or self.hsv_v > 0:
            rgb_np = _hsv_jitter(rgb_np, self.hsv_h, self.hsv_s, self.hsv_v)

        return rgb_np, thm_np, boxes, labels

    # ─────────────────────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        if self.augment and random.random() < self.mosaic_prob:
            # ---- Mosaic augmentation ----
            indices = [idx] + random.choices(range(len(self)), k=3)
            raw = [self._load_sample(i) for i in indices]
            rgb_np, thm_np, boxes, labels = _mosaic_4(raw, self.img_size)
            if self.augment:
                rgb_np, thm_np, boxes, labels = self._augment(rgb_np, thm_np, boxes, labels)
        else:
            rgb_np, thm_np, boxes, labels = self._load_sample(idx)
            if self.augment:
                rgb_np, thm_np, boxes, labels = self._augment(rgb_np, thm_np, boxes, labels)

        # ---- Clamp boxes to image bounds ----
        s = float(self.img_size)
        if len(boxes):
            boxes = boxes.clamp(min=0, max=s)
            valid = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            boxes  = boxes[valid]
            labels = labels[valid]

        # ---- Convert to tensors ----
        rgb_t = _to_tensor_norm(rgb_np)
        thm_t = _to_tensor_norm(thm_np)

        target = {'boxes': boxes, 'labels': labels}

        return rgb_t, thm_t, target


# ──────────────────────────────────────────────────────────────────────────────
# HSV jitter (RGB only)
# ──────────────────────────────────────────────────────────────────────────────

def _hsv_jitter(img_np, h_gain, s_gain, v_gain):
    """
    Apply random HSV jitter to a uint8 RGB numpy array.
    Modifies hue, saturation, and value in-place-like fashion.
    """
    try:
        import cv2
        r = np.random.uniform(-1, 1, 3) * [h_gain, s_gain, v_gain] + 1
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        dtype = hsv.dtype
        x = np.arange(0, 256, dtype=np.float32)
        lut_h = ((x * r[0]) % 180).astype(dtype)
        lut_s = np.clip(x * r[1], 0, 255).astype(dtype)
        lut_v = np.clip(x * r[2], 0, 255).astype(dtype)
        hsv[..., 0] = cv2.LUT(hsv[..., 0], lut_h)
        hsv[..., 1] = cv2.LUT(hsv[..., 1], lut_s)
        hsv[..., 2] = cv2.LUT(hsv[..., 2], lut_v)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    except ImportError:
        # Fallback: simple brightness jitter
        v = 1 + random.uniform(-v_gain, v_gain)
        return np.clip(img_np.astype(np.float32) * v, 0, 255).astype(np.uint8)


# ──────────────────────────────────────────────────────────────────────────────
# Collate function
# ──────────────────────────────────────────────────────────────────────────────

def collate_fn_paired(batch):
    """
    Collate a batch of (rgb_tensor, thm_tensor, target) tuples.

    Returns:
        rgb_images:    list of (3, H, W) tensors
        thm_images:    list of (3, H, W) tensors
        targets:       list of dicts {'boxes': (N,4), 'labels': (N,)}
    """
    rgb_images = [item[0] for item in batch]
    thm_images = [item[1] for item in batch]
    targets    = [item[2] for item in batch]
    return rgb_images, thm_images, targets


# ──────────────────────────────────────────────────────────────────────────────
# Dataset builder from YAML config
# ──────────────────────────────────────────────────────────────────────────────

def build_datasets_from_yaml(yaml_path, img_size=640, augment_train=True):
    """
    Build train and val PairedRGBThermalDataset instances from a YOLO-style YAML.

    Expected YAML structure (full_combined_yolo11.yaml):
        path: /content/SGGF-Net/data
        train:
          - hit-uav-2class/images/train
          - DroneRGBT/thermal/images/train
          - DroneRGBT/rgb/images/train
        val:
          - hit-uav-2class/images/val
          - DroneRGBT/thermal/images/val
          - DroneRGBT/rgb/images/val
        nc: 2
        names: {0: Person, 1: Vehicle}

    HIT-UAV:  thermal-only — rgb_dir == thermal_dir
    DroneRGBT: two consecutive entries (thermal, rgb) are paired together.
               The thermal entry provides the labels.

    Returns:
        train_dataset, val_dataset
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required: pip install pyyaml")

    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)

    base_path = cfg.get('path', '/')

    def resolve(rel):
        return os.path.join(base_path, rel)

    def build_split(split_key):
        paths = cfg.get(split_key, [])
        if isinstance(paths, str):
            paths = [paths]

        rgb_dirs     = []
        thermal_dirs = []
        label_dirs   = []

        # Strategy: group paths by dataset prefix.
        # - Paths containing '/thermal/' and '/rgb/' are DroneRGBT paired sets.
        # - All other paths are thermal-only (HIT-UAV-style).
        thermal_paths = [p for p in paths if '/thermal/' in p or 'thermal' in os.path.basename(p)]
        rgb_paths     = [p for p in paths if '/rgb/'     in p or 'rgb'     in os.path.basename(p)]
        other_paths   = [p for p in paths if p not in thermal_paths and p not in rgb_paths]

        # HIT-UAV style (thermal only): rgb = thermal, labels alongside images
        for p in other_paths:
            img_dir = resolve(p)
            lbl_dir = img_dir.replace('/images/', '/labels/')
            rgb_dirs.append(img_dir)
            thermal_dirs.append(img_dir)
            label_dirs.append(lbl_dir)

        # DroneRGBT: pair thermal with matching rgb by index
        for thm_p in thermal_paths:
            thm_img_dir = resolve(thm_p)
            thm_lbl_dir = thm_img_dir.replace('/images/', '/labels/')
            # Find corresponding RGB path (same split suffix)
            suffix = thm_p.split('/thermal/')[-1]  # e.g. 'images/train'
            rgb_img_dir = None
            for rp in rgb_paths:
                if rp.endswith(suffix):
                    rgb_img_dir = resolve(rp)
                    break
            if rgb_img_dir is None:
                # Fall back: use thermal as RGB too
                rgb_img_dir = thm_img_dir

            rgb_dirs.append(rgb_img_dir)
            thermal_dirs.append(thm_img_dir)
            label_dirs.append(thm_lbl_dir)

        return rgb_dirs, thermal_dirs, label_dirs

    train_rgb, train_thm, train_lbl = build_split('train')
    val_rgb,   val_thm,   val_lbl   = build_split('val')

    train_dataset = PairedRGBThermalDataset(
        rgb_dirs=train_rgb, thermal_dirs=train_thm, label_dirs=train_lbl,
        img_size=img_size, augment=augment_train,
    )
    val_dataset = PairedRGBThermalDataset(
        rgb_dirs=val_rgb, thermal_dirs=val_thm, label_dirs=val_lbl,
        img_size=img_size, augment=False,
    )

    return train_dataset, val_dataset
