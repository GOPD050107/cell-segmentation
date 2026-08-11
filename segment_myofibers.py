"""
Cross-sectional myofiber cell segmentation.

The input images are pre-processed (binary, wall-detected) micrographs of
skeletal muscle. Some regions/images show fibers cut in cross-section (cells
appear as closed, roughly round/polygonal wall outlines - the region of
interest), others show fibers cut longitudinally (parallel striations - not
of interest). Cell interiors also contain fine fibrillar texture ("dots")
that must NOT be mistaken for cell walls.

Pipeline per image
-------------------
1. Binarize the (already near-binary) input.
2. Build a "tissue" mask (foreground vs. true black background) via
   morphological closing, bridging the small dashes/gaps in the traced
   walls without erasing real background.
3. Gaussian-blur the binary image into a continuous "density" surface.
   A solid wall stroke stays high after blurring (it is thick and dense),
   while the fine interior fibrils - being thin and sparse - are smoothed
   down to a lower, flatter level. This turns wall curves into elevation
   ridges without ever having to binarize/skeletonize them explicitly.
4. Find cell centers with an h-maxima transform on the inverted, blurred
   surface (suppresses shallow local peaks caused by interior texture,
   keeping only genuine cell-center basins) and use them as seeds for a
   marker-controlled watershed constrained to the tissue mask. Watershed
   naturally stops at the wall ridges, which keeps adjacent cells separate.
5. Each watershed region is scored by area / solidity / eccentricity.
   Regions shaped like a real cross-sectional cell are kept; long thin
   slivers (longitudinal striation) or oversized fused/background regions
   are dropped. This is both the per-cell filter AND (via the fraction of
   the image covered by kept regions) the accept/reject test for the whole
   image - the "segmentation algorithm + threshold" the image is judged by.
6. If the image clears --min-roi-fraction / --min-cells, its cross-sectional
   region of interest is written out at the SAME canvas size as the input
   (no bounding-box crop, so pixel geometry/aspect ratio is preserved) with
   every pixel outside the accepted cells zeroed out. Otherwise the image is
   skipped and only logged.

Outputs (written under --output-dir)
-------------------------------------
roi/<name>_roi.png       - original pixels, non-ROI pixels set to 0
labels/<name>_labels.png - uint16 per-cell label map, non-ROI = 0
overlay/<name>_overlay.png - colored QC visualization
cells.csv                - per-cell measurements for every kept image
summary.csv              - per-image kept/skipped decision + stats
"""

import argparse
import csv
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from skimage import morphology, measure, segmentation

warnings.filterwarnings("ignore", category=FutureWarning)


def segment_image(binary, params):
    """Run the wall-aware watershed pipeline on one binary image.

    Returns (labels, tissue_mask, kept_label_ids, regionprops list).
    """
    binf = binary.astype(np.float32)

    tissue_mask = morphology.closing(binary, morphology.disk(params["closing_radius"]))
    tissue_mask = morphology.remove_small_holes(tissue_mask, area_threshold=params["fill_holes_area"])
    tissue_mask = morphology.remove_small_objects(tissue_mask, min_size=params["min_tissue_area"])

    elevation = cv2.GaussianBlur(binf, (0, 0), params["sigma"])
    inverted = elevation.max() - elevation
    peaks = morphology.h_maxima(inverted, params["h"])
    markers = measure.label(peaks) * tissue_mask

    labels = segmentation.watershed(elevation, markers=markers, mask=tissue_mask)
    props = measure.regionprops(labels)

    kept = [
        p.label
        for p in props
        if params["min_cell_area"] < p.area < params["max_cell_area"]
        and p.solidity > params["min_solidity"]
        and p.eccentricity < params["max_eccentricity"]
    ]
    return labels, tissue_mask, kept, props


def process_one(path, out_dir, params):
    name = os.path.splitext(os.path.basename(path))[0]
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return {"image": name, "status": "error", "reason": "unreadable", "roi_fraction": 0, "n_cells": 0}

    binary = img > 0
    labels, tissue_mask, kept, props = segment_image(binary, params)

    roi_mask = np.isin(labels, kept) if kept else np.zeros_like(binary)
    roi_fraction = float(roi_mask.mean())
    n_cells = len(kept)

    accepted = roi_fraction >= params["min_roi_fraction"] and n_cells >= params["min_cells"]

    row = {
        "image": name,
        "status": "kept" if accepted else "skipped",
        "roi_fraction": round(roi_fraction, 4),
        "n_cells": n_cells,
        "n_regions_total": len(props),
    }

    cell_rows = []
    if accepted:
        cell_labels_img = np.where(roi_mask, labels, 0).astype(np.uint16)

        roi_pixels = np.where(roi_mask, img, 0).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, "roi", f"{name}_roi.png"), roi_pixels)
        cv2.imwrite(os.path.join(out_dir, "labels", f"{name}_labels.png"), cell_labels_img)

        overlay = make_overlay(img, cell_labels_img)
        cv2.imwrite(os.path.join(out_dir, "overlay", f"{name}_overlay.png"), overlay)

        by_label = {p.label: p for p in props}
        for lab in kept:
            p = by_label[lab]
            cy, cx = p.centroid
            cell_rows.append({
                "image": name,
                "cell_id": lab,
                "area_px": p.area,
                "equivalent_diameter_px": round(p.equivalent_diameter, 2),
                "centroid_x": round(cx, 1),
                "centroid_y": round(cy, 1),
                "eccentricity": round(p.eccentricity, 3),
                "solidity": round(p.solidity, 3),
            })

    return row, cell_rows


def make_overlay(gray_img, cell_labels_img):
    rng = np.random.default_rng(0)
    max_label = int(cell_labels_img.max())
    colors = rng.integers(60, 255, size=(max_label + 1, 3))
    colors[0] = 0
    fill = colors[cell_labels_img].astype(np.uint8)

    base = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    mask3 = (cell_labels_img > 0)[..., None]
    blended = np.where(mask3, (0.45 * base + 0.55 * fill[..., ::-1]).astype(np.uint8), base)

    boundaries = segmentation.find_boundaries(cell_labels_img, mode="outer")
    blended[boundaries] = (0, 0, 255)
    return blended


# Wrapper so the worker only needs a plain path + params dict (picklable for multiprocessing).
def _worker(args):
    path, out_dir, params = args
    try:
        return process_one(path, out_dir, params)
    except Exception as exc:  # keep a single bad image from killing the batch
        name = os.path.splitext(os.path.basename(path))[0]
        return {"image": name, "status": "error", "reason": str(exc), "roi_fraction": 0, "n_cells": 0}, []


def default_params():
    return {
        "closing_radius": 10,
        "fill_holes_area": 400,
        "min_tissue_area": 500,
        "sigma": 5.0,
        "h": 0.22,
        "min_cell_area": 2500,
        "max_cell_area": 90000,
        "min_solidity": 0.65,
        "max_eccentricity": 0.96,
        "min_roi_fraction": 0.05,
        "min_cells": 5,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", default="Dataset")
    parser.add_argument("--output-dir", default="Output")
    parser.add_argument("--sigma", type=float, default=5.0, help="Gaussian blur sigma for the wall elevation map")
    parser.add_argument("--h", type=float, default=0.22, help="h-maxima suppression depth for marker sensitivity")
    parser.add_argument("--closing-radius", type=int, default=10)
    parser.add_argument("--min-cell-area", type=float, default=2500)
    parser.add_argument("--max-cell-area", type=float, default=90000)
    parser.add_argument("--min-solidity", type=float, default=0.65)
    parser.add_argument("--max-eccentricity", type=float, default=0.96)
    parser.add_argument("--min-roi-fraction", type=float, default=0.05,
                         help="Minimum image area fraction covered by cell-like regions to accept the image")
    parser.add_argument("--min-cells", type=int, default=5,
                         help="Minimum number of cell-like regions to accept the image")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N images (for testing)")
    args = parser.parse_args()

    params = default_params()
    for key in ["sigma", "h", "closing_radius", "min_cell_area", "max_cell_area",
                "min_solidity", "max_eccentricity", "min_roi_fraction", "min_cells"]:
        params[key] = getattr(args, key.replace("-", "_"))

    for sub in ["roi", "labels", "overlay"]:
        os.makedirs(os.path.join(args.output_dir, sub), exist_ok=True)

    paths = sorted(
        os.path.join(args.input_dir, f)
        for f in os.listdir(args.input_dir)
        if f.lower().endswith((".png", ".tif", ".tiff", ".jpg", ".jpeg"))
    )
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        print(f"No images found in {args.input_dir}")
        sys.exit(1)

    summary_rows = []
    cell_rows_all = []
    t0 = time.time()
    done = 0

    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(_worker, (p, args.output_dir, params)) for p in paths]
        for fut in as_completed(futures):
            row, cell_rows = fut.result()
            summary_rows.append(row)
            cell_rows_all.extend(cell_rows)
            done += 1
            status = row["status"]
            print(f"[{done}/{len(paths)}] {row['image']}: {status} "
                  f"(roi_fraction={row['roi_fraction']:.3f}, n_cells={row['n_cells']}) "
                  f"[{time.time()-t0:.0f}s elapsed]")

    summary_rows.sort(key=lambda r: r["image"])
    with open(os.path.join(args.output_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "status", "roi_fraction", "n_cells", "n_regions_total", "reason"])
        writer.writeheader()
        for row in summary_rows:
            row.setdefault("reason", "")
            row.setdefault("n_regions_total", "")
            writer.writerow(row)

    with open(os.path.join(args.output_dir, "cells.csv"), "w", newline="") as f:
        fieldnames = ["image", "cell_id", "area_px", "equivalent_diameter_px",
                      "centroid_x", "centroid_y", "eccentricity", "solidity"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(cell_rows_all)

    n_kept = sum(1 for r in summary_rows if r["status"] == "kept")
    n_skipped = sum(1 for r in summary_rows if r["status"] == "skipped")
    n_error = sum(1 for r in summary_rows if r["status"] == "error")
    print(f"\nDone in {time.time()-t0:.0f}s. kept={n_kept} skipped={n_skipped} errors={n_error} "
          f"total_cells={len(cell_rows_all)}")


if __name__ == "__main__":
    main()
