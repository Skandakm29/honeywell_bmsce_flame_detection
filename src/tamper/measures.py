"""Per-frame image measurements for the Week 5 tamper checks (NumPy/OpenCV only, no model).

Everything is measured on a small greyscale copy (analysis_width, default 320 px, proportional height) and on a
coarse grid of cells (default 8 x 6), so the numbers do not depend on the camera resolution.

- brightness: mean grey, share of near-black and of saturated pixels;
- sharpness: mean squared Sobel gradient (Tenengrad energy) per cell. The plain mean gradient hardly drops when a
  step edge is blurred (the edge only spreads out); its energy does;
- detail per cell: edge strength and grey standard deviation (a lens cover has neither);
- frame difference: mean absolute grey difference to the previous frame (sensor noise baseline / frozen check),
  and an exact hash of the raw frame bytes (a stuck stream repeats the identical buffer).
"""
import zlib

import cv2
import numpy as np

DARK_PIXEL = 20      # grey level at or below which a pixel counts as near-black
SATURATED_PIXEL = 250


def analysis_size(frame_shape, width):
    h, w = frame_shape[:2]
    return width, max(1, round(h * width / w))


def grey_small(frame, width):
    """Unblurred float32 grey image at the analysis size."""
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.resize(grey, analysis_size(frame.shape, width), interpolation=cv2.INTER_AREA).astype(np.float32)


def edges(grey):
    return cv2.magnitude(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))


def cell_means(image, cols, rows):
    """Mean of image over each cell of a cols x rows grid -> float [rows, cols]."""
    return cv2.resize(image, (cols, rows), interpolation=cv2.INTER_AREA)


def measure(grey, cols, rows):
    """All single-frame measurements of an analysis grey image."""
    e = edges(grey)
    mean = cell_means(grey, cols, rows)
    square = cell_means(grey * grey, cols, rows)
    return dict(mean=float(grey.mean()), median=float(np.median(grey)),
                dark_share=float((grey <= DARK_PIXEL).mean()),
                saturated_share=float((grey >= SATURATED_PIXEL).mean()),
                sharpness=float((e * e).mean()), cell_edge=cell_means(e, cols, rows),
                cell_energy=cell_means(e * e, cols, rows),
                cell_std=np.sqrt(np.maximum(square - mean * mean, 0)), cell_mean=mean)


def frame_hash(frame):
    return zlib.crc32(np.ascontiguousarray(frame).data)


def gain(reference_median, live_median):
    """Brightness gain that maps the live image onto the reference (edges and std scale with brightness)."""
    return float(np.clip(reference_median / max(1., live_median), .25, 4.))


def covered_cells(live, reference, cfg):
    """Cells with no detail now that had detail in the reference: (covered bool [rows, cols], judgeable bool)."""
    g = gain(reference['median'], live['median'])
    judgeable = reference['cell_edge'] >= cfg['min_reference_cell_edge']
    covered = (judgeable & (live['cell_edge'] * g < cfg['cell_edge_ratio'] * reference['cell_edge'])
               & (live['cell_std'] * g < cfg['cell_max_std']))
    return covered, judgeable


def border_component_share(covered, judgeable, must_touch_border):
    """Share of the judgeable cells that are covered, counting only covered regions touching the frame border
    when must_touch_border (a cover at the lens comes in from the edge or fills the view)."""
    total = int(judgeable.sum())
    if not total:
        return 0.
    if not must_touch_border:
        return float(covered.sum() / total)
    count, labels = cv2.connectedComponents(covered.astype(np.uint8), connectivity=4)
    border = np.zeros_like(covered)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    keep = np.zeros(count, bool)
    for i in range(1, count):
        keep[i] = (border & (labels == i)).any()
    return float((keep[labels] & covered).sum() / total)


def sharpness_ratio(live, reference, min_reference_cell_edge):
    """Live gradient energy over the reference's, on cells that had detail, brightness-corrected (energy scales
    with the square of the brightness gain)."""
    judgeable = reference['cell_edge'] >= max(min_reference_cell_edge, 1e-6)
    ref = float(reference['cell_energy'][judgeable].sum())
    if ref <= 0:
        return None
    return float(live['cell_energy'][judgeable].sum() * gain(reference['median'], live['median']) ** 2 / ref)
