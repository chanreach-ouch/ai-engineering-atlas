# Module 09 Exercise Solutions

Complete solutions for Section 11 exercises across `01`–`12`.

## Lesson 01 — Digital Images & OpenCV
- BT.601 grayscale: Red `(255,0,0) -> 76.245`, Green `(0,255,0) -> 149.685`, Blue `(0,0,255) -> 29.07`.
```python
def letterbox_resize(img: np.ndarray, target_size=(64, 64)) -> np.ndarray:
    th, tw = target_size
    h, w = img.shape[:2]
    scale = min(th / h, tw / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((th, tw, *img.shape[2:]), dtype=img.dtype)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = resized
    return canvas
```

## Lesson 02 — Filtering & Edge Detection
```python
def scratch_median_filter_3x3(img: np.ndarray) -> np.ndarray:
    padded = np.pad(img, 1, mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, (3, 3))
    return np.median(win, axis=(-2, -1)).astype(img.dtype)
```

## Lesson 03 — Convolution, Padding, Stride & Pooling
- `Conv2d(16, 32, 5, stride=1, padding=2)` on `(8, 16, 28, 28)` $\\to$ `(8, 32, 28, 28)`, params $= 32 \\times (16 \\times 25 + 1) = 12{,}832$.

## Lesson 04 — CNN Forward & Backward
- `Conv2d` `db` sums over all `(B, H_out, W_out)` positions because each output channel bias shifts every spatial output cell; `Linear` has no spatial grid so `db` sums only over `(B,)`.

## Lesson 05 — Classic CNNs
- `512 * 7 * 7 * 4096 + 4096 = 102,764,544` (~102.8M parameters!).

## Lesson 06 — Modern CNNs
- Standard `Conv2d(128, 256, 3)` $= 294{,}912$; Depthwise Separable $= 128 \\times 9 + 128 \\times 256 = 1{,}152 + 32{,}768 = 33{,}920$ (~8.7x reduction!).

## Lesson 07 — Data Augmentation & Transfer
- Safe for OCR: small rotation ($\\pm 5^\\circ$), affine slant/shear, contrast/brightness jitter, Gaussian blur/noise. Unsafe: horizontal/vertical flips (`p=0.5` mirrors characters!).

## Lesson 08 — Object Detection
```python
def class_aware_nms(boxes, scores, class_ids, iou_thresh=0.5):
    keep = []
    for c in np.unique(class_ids):
        idx = np.where(class_ids == c)[0]
        kept_local = nms_scratch(boxes[idx], scores[idx], iou_thresh)
        keep.extend(idx[kept_local].tolist())
    return keep
```

## Lesson 09 — Segmentation & U-Net
- `TP=40, FP=10, FN=10`: `IoU = 40 / (40+10+10) = 40/60 = 0.6667`; `Dice = 80 / (80+10+10) = 0.80`; `2 * 0.6667 / (1 + 0.6667) = 0.80`.

## Lesson 10 — Vision Transformers (ViT)
- `224x224` with `P=14`: `(224/14)^2 = 16^2 = 256` tokens, each raw flattened patch has dimension `14 * 14 * 3 = 588`.

## Lesson 11 — OCR & CTC
- `["-", "A", "A", "-", "A", "B", "B", "-", "C"]` collapses consecutive duplicates to `["-", "A", "-", "A", "B", "-", "C"]`, then strips `-` $\\to$ `"AABC"`.

## Lesson 12 — Document Preprocessing & Khmer OCR
```python
def order_quad_points(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)
```
