# Cell Segmentation — Cross-Sectional Myofibers

Segments individual myofiber cells from pre-processed (wall-detected, binary)
skeletal muscle micrographs. Images may mix cross-sectional fibers (round/
polygonal wall outlines — the region of interest) with longitudinal fibers
(parallel striations — not of interest) and fine interior fibrillar texture
that must not be mistaken for cell walls.

**Result on this dataset:** 178 images processed, 91 kept, 87 skipped, 3,166 cells segmented.

![Input wall map above, segmented cells below](docs/before-after.jpg)

*Upper: input wall map. Lower: accepted cells. Uncolored fibers were missed, and some regions merge several fibers.*

## What it does

For every image in `Dataset/`:

1. Builds a tissue (foreground) mask via morphological closing.
2. Blurs the binary wall map into a density surface, where solid wall
   strokes stay high while thin/sparse interior texture is smoothed down —
   turning wall curves into elevation ridges without explicit wall tracing.
3. Places one watershed marker per cell via h-maxima suppression on the
   inverted surface, then runs a marker-controlled watershed constrained to
   the tissue mask, so touching cells are kept separate rather than merged.
4. Scores each resulting region by area/solidity/eccentricity to keep only
   cell-shaped regions and drop longitudinal slivers or fused/background
   blobs.
5. Accepts or skips the whole image based on how much of it is covered by
   cell-like regions (`--min-roi-fraction`, `--min-cells`) — the
   segmentation algorithm doubles as the accept/reject test.
6. Accepted images are written back out at their **original canvas size**
   (no bounding-box crop, so pixel geometry/aspect ratio is preserved) with
   everything outside the accepted cells zeroed out.

## Usage

```bash
pip install opencv-python-headless scikit-image numpy scipy pandas
python segment_myofibers.py --input-dir Dataset --output-dir Output
```

Key tunable thresholds (see `python segment_myofibers.py --help` for all):

| Flag | Default | Meaning |
|---|---|---|
| `--sigma` | 5.0 | Blur size for the wall elevation map |
| `--h` | 0.22 | h-maxima marker sensitivity (lower = more markers/splits) |
| `--min-cell-area` / `--max-cell-area` | 2500 / 90000 | Valid cell size range (px²) |
| `--min-solidity` | 0.65 | How convex/compact a region must be to count as a cell |
| `--max-eccentricity` | 0.96 | How elongated a region may be to count as a cell |
| `--min-roi-fraction` | 0.05 | Min. fraction of the image that must be cell-like to accept it |
| `--min-cells` | 5 | Min. number of cells to accept the image |

These were tuned by eye on this dataset; noisy/differently-scaled batches
may need retuning — the `overlay/` output is meant for that visual QC.

## Output (`Output/`)

- `roi/<name>_roi.png` — original pixels, non-ROI pixels zeroed out
- `labels/<name>_labels.png` — uint16 per-cell label map, non-ROI = 0
- `overlay/<name>_overlay.png` — colored QC visualization with cell outlines
- `cells.csv` — per-cell measurements (area, diameter, centroid, eccentricity, solidity) for every kept image
- `summary.csv` — per-image kept/skipped decision and stats

Across this dataset's 178 images: 91 kept, 87 skipped, 3166 cells segmented.

## Limitations

- There is no manually annotated ground truth, so accuracy has not been measured.
- Low-contrast walls can leave neighboring fibers merged. Check `overlay/` before using the measurements.
- Areas and diameters are in pixels.

## Related

[myofiber-pipeline](https://github.com/GOPD050107/myofiber-pipeline) works from the original H&E images and uses Cellpose as its primary method.
