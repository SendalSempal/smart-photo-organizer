# Smart Photo Organizer & Blur Detector

A lightweight, 100% offline Python automation pipeline that extracts EXIF metadata, evaluates image sharpness and exposure, and sorts mixed **JPEG + standalone Nikon `.NEF` (RAW)** photos into review folders—without calling paid APIs.

## Problem

Manual photo culling across mixed lighting, high ISO, and wide-aperture (`f/1.4`–`f/2.0`) shoots is slow and error-prone. Standard off-the-shelf Laplacian blur detectors fail on real DSLR images because high-ISO grain artificially inflates sharpness scores while shallow depth of field (`bokeh`) and long-exposure night shots trigger false alarms.

## How It Works

1. **EXIF Extraction (`Pillow` + `rawpy` fallback):** Reads camera model, capture date (`YYYY-MM`), ISO, focal length, shutter speed, and aperture. Standalone `.NEF` files are evaluated via their embedded JPEG preview using `rawpy` (no heavy RAW demosaicing).
2. **ISO-Adaptive Visual Analysis (`OpenCV`):**
   - Resizes image width to `1000 px` for consistent, fast scoring.
   - Applies `GaussianBlur` (`3x3` normally; `5x5` for `ISO >= 1600`) to suppress high-ISO noise.
   - Splits the grayscale image into a `6x6` grid and takes the mean of the **top 3 sharpest tiles** (reducing bokeh penalty and single-tile noise spikes).
   - Computes average brightness, contrast (`std`), and `Sobel` / Tenengrad score alongside `Laplacian` for comparison in the CSV report.
3. **Hybrid Triage Labeling & Safe Copy (`shutil.copy2`):** Routes **copies** (never moves or deletes originals) into `YYYY-MM/<LABEL>/`:
   - `LONG_EXPOSURE` (`shutter >= 1.0s`) — protects tripod night shots.
   - `RISIKO_SHAKE` (`shutter > 1 / focal_length`) — flags slow handheld shutter speeds.
   - `CEK_GELAP` (`brightness < 45`) — separates dark scenes from true blur.
   - `CEK_BLUR` (`sharpness < 35`) — routes soft/blurry shots for quick manual review.
   - `AMAN` — passes all checks.

## Benchmark & Evaluation (20-Image Test Set)

- **Dataset:** 20 real images (19 `.jpg`, 1 standalone `.nef`) across daylight, night, `f/1.4` bokeh, and high ISO (`100`–`4500`).
- **Speed & Cost:** **`6.17 s`** total (`~0.31 s/file`), 100% local/offline, **$0 API cost**.
- **Detection Improvement (Blur/Soft Ground Truth = 3 images):**

| Version                                                                    | `CEK_BLUR` Flagged |     Recall     |   Precision   |                                                                 Key Change |
| :------------------------------------------------------------------------- | :----------------: | :------------: | :-----------: | -------------------------------------------------------------------------: |
| v1 (`3x3` blur, split `40/15` thresholds)                                  |       2 / 20       |   33% (1/3)    |   50% (1/2)   |                               Missed ISO 3200 & ISO 4500 soft/blurry shots |
| v1.1 (`5x5` blur at `ISO>=1600`, top-3 `6x6` grid, unified `35` threshold) |       5 / 20       | **100% (3/3)** | **60% (3/5)** | Caught all confirmed blur/soft images; reduced blur-triage load by **75%** |

_Output visualization & CSV sample are included in `output_example/`._

## Output Preview

![Summary Chart](output_example/ringkasan_foto.png)

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Place test .jpg/.jpeg/.nef files into sample_photos/
python src/photo_organizer.py
```
