# Smart Photo Organizer & Blur Detector (v1.2)

A lightweight, 100% offline Python automation and classical Computer Vision pipeline that extracts EXIF metadata, evaluates image sharpness and histogram-based exposure clipping, and safely sorts mixed **JPEG + standalone Nikon `.NEF` (RAW)** photos into review folders—at zero API cost.

## Problem

Manual photo culling across mixed lighting, high ISO, and wide-aperture (`f/1.4`–`f/2.0`) shoots is slow and error-prone. Standard off-the-shelf Laplacian blur detectors fail on real DSLR images because high-ISO grain artificially inflates sharpness scores, while shallow depth of field (`bokeh`) and long-exposure night shots trigger false alarms. Relying on mean brightness alone can also misclassify high-contrast scenes as overexposed or dark.

## How It Works

1. **EXIF Extraction (`Pillow` + `rawpy` fallback):** Reads camera model, capture date (`YYYY-MM`), ISO, focal length, shutter speed, and aperture. Standalone `.NEF` files are evaluated via their embedded JPEG preview using `rawpy` (no heavy RAW demosaicing).
2. **ISO-Adaptive Visual Analysis (`OpenCV` + `NumPy`):**
   - Resizes image width to `1000 px` for consistent, fast scoring.
   - Computes average brightness, contrast (`std`), and **histogram clipping percentages** (`shadow_clip_pct` for pixels `<= 5` and `highlight_clip_pct` for pixels `>= 250`).
   - Applies `GaussianBlur` (`3x3` normally; `5x5` for `ISO >= 1600`) to suppress high-ISO noise.
   - Splits the grayscale image into a `6x6` grid and averages the **top 3 sharpest tiles** (reducing bokeh penalty and single-tile noise spikes), recording `Sobel` / Tenengrad alongside `Laplacian` for comparison in the CSV report.
3. **Hybrid Triage Labeling:** Evaluates conditions in priority order to prevent sharp dark shots or tripod shots from being mislabeled as blurry:
   - `LONG_EXPOSURE` (`shutter >= 1.0s`) — protects tripod night shots.
   - `RISIKO_SHAKE` (`shutter > 1 / focal_length`) — flags slow handheld shutter speeds.
   - `CEK_OVEREXPOSED` (`highlight_clip_pct >= 5.0%`) — flags potential blown highlights.
   - `CEK_GELAP` (`brightness < 45` or `shadow_clip_pct >= 25.0%`) — separates dark/crushed-shadow scenes from true blur.
   - `CEK_BLUR` (`sharpness < 35`) — routes soft/blurry shots for quick manual review.
   - `AMAN` — passes all checks.
4. **Configurable Non-Destructive Sorting (`shutil.copy2`):** Routes **copies** (never moves or deletes originals) using `MODE_SORTIR` in `src/photo_organizer.py`:
   - `"tanggal"` → `YYYY-MM/<LABEL>/`
   - `"lensa"` → `<focal>mm_f<aperture>/<LABEL>/` (e.g., `50mm_f1.4/AMAN/`)

## Key Insight: Why Histogram Clipping Beats Mean Brightness

Inspecting full-resolution histograms revealed why `gray.mean()` alone is misleading on high-contrast shots:

- **`ROY_3745.JPG`** (taken directly under a billiard table lamp): mean brightness is `161.1`, which looks bright/overexposed on paper—yet its histogram is **bimodal** (two separate peaks for dark background and bright lamp zone) with **`0.0%` shadow clipping and `0.0%` highlight clipping**. It is _not_ blown out.
- **`ROY_1702.JPG`** (night long exposure): mean `12.7`, **`34.4%` shadow clipping**, `0.0%` highlight clipping—properly protected by the `LONG_EXPOSURE` rule.
- **`ROY_2338.JPG`** (balanced scene): mean `79.0`, `0.4%` shadow clipping, `0.1%` highlight clipping.

## Benchmark & Evaluation (20-Image Test Set)

- **Dataset:** 20 real images (19 `.jpg`, 1 standalone `.nef`) across daylight, night, `f/1.4` bokeh, and high ISO (`100`–`4500`).
- **Speed & Cost (v1.1 benchmark):** **`6.17 s`** total (`~0.31 s/file`), 100% local/offline, **$0 API cost**.
- **Detection Evolution (Confirmed Blur/Soft Ground Truth = 3 images):**

| Version                                                     | `CEK_BLUR` Flagged |     Recall     |   Precision   | Key Change                                                                   |
| :---------------------------------------------------------- | :----------------: | :------------: | :-----------: | :--------------------------------------------------------------------------- |
| v1 (`3x3` blur, `6x6` max, split `40/15`)                   |       2 / 20       |   33% (1/3)    |   50% (1/2)   | Missed ISO `3200` & `4500` soft/blurry shots                                 |
| v1.1 (`5x5` blur at `ISO>=1600`, top-3 `6x6`, unified `35`) |       5 / 20       | **100% (3/3)** | **60% (3/5)** | Caught all confirmed blur/soft images; cut blur-review load by **75%**       |
| v1.2 (+ histogram clipping & lens-sorting mode)             |       5 / 20       | **100% (3/3)** | **60% (3/5)** | Added `CEK_OVEREXPOSED` (`2` flagged) & `"tanggal"`/`"lensa"` folder routing |

- **v1.2 Label Distribution (20 images):** `10 AMAN`, `5 CEK_BLUR`, `2 CEK_OVEREXPOSED`, `1 LONG_EXPOSURE`, `1 RISIKO_SHAKE`, `1 CEK_GELAP`.

_Sample CSV report and summary chart are included in `output_example/`._

## Output Preview

![Summary Chart](output_example/ringkasan_foto.png)

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Place test .jpg/.jpeg/.nef files into sample_photos/
python src/photo_organizer.py
```

To sort output folders by lens instead of capture month, change line:

```python
MODE_SORTIR = "lensa"   # default: "tanggal"
```

## Known Limitations & Next Improvements

- **Extreme `f/1.4` bokeh under bright light:** Shallow depth of field over smooth lit surfaces can still produce low edge scores (`CEK_BLUR` false positive).
- **`ISO 1600` smoothing trade-off:** `GaussianBlur(5x5)` at `ISO >= 1600` suppresses noise well at ISO `3200`–`4500` but can push borderline sharp `ISO 1600` frames into manual review.
- **Exposure clipping threshold validation:** Initial `highlight_clip_pct >= 5.0%` and `shadow_clip_pct >= 25.0%` rules need visual verification against a larger labeled set (100+ photos).
- **Planned v2:** Test raising the `5x5` smoothing trigger to `ISO >= 3200` on a larger dataset and explore subject-region scoring to avoid bokeh penalties.
