# AI-Powered Image Restoration Tool 

An automated, diagnostic-driven pipeline for restoring and enhancing degraded historical photographs and archives. The system automatically detects image degradation types—such as Gaussian/impulse noise, blur, and poor contrast—and dynamically applies custom-designed and hardware-optimized restoration filters.

---

## Key Features

* **Smart Image Diagnostics (No-Reference)**: 
  * Estimates noise standard deviation ($\sigma$) using the Laplacian-based *Immerkaer* method.
  * Calculates impulse noise ratio (salt-and-pepper) using localized median deviation masks.
  * Analyzes blur/sharpness score using Laplacian variance benchmarks.
  * Measures contrast standard deviation and dynamic range on color-safe luminance channels.
* **Multi-Stage Restoration Pipeline**:
  * **Denoising**: Selectable Median filtering (custom convolve or OpenCV) and Bilateral filtering (to reduce noise while preserving sharp boundaries).
  * **Contrast Enhancement**: Convert to LAB or YCrCb color spaces to apply contrast stretching (1st/99th percentiles), Global Histogram Equalization, or Contrast Limited Adaptive Histogram Equalization (CLAHE) strictly on the luminance channel, keeping colors natural.
  * **Detail Restoration**: Sharpens features using Laplacian sharpening or Unsharp Masking (gated to prevent noise amplification).
* **Simulation Sandbox**:
  * Inject synthetic Gaussian/impulse noise and Gaussian/motion blur into clean reference images to benchmark the restoration pipeline.
  * Evaluate restoration accuracy using standard full-reference metrics: **MSE**, **PSNR (dB)**, and **SSIM**.
* **Double Interface**:
  * **CLI Batch Runner**: Run automated analysis and restoration on full datasets, exporting side-by-side dashboards and detailed summary reports.
  * **Interactive Streamlit Web Dashboard**: Tuning controls, custom file upload, error heatmaps, interactive charts, and canvas exports.

---

## Repository Structure

```
├── data/
│   ├── old_photo_01.jpg       # Scanned historical photograph samples
│   └── output/                # Restored outputs, dashboards, and markdown reports
├── src/
│   └── restoration/
│       ├── __init__.py        # Package exports
│       ├── blur.py            # Blur diagnostics (Laplacian Var) & simulators
│       ├── enhancement.py     # Color-space aware contrast/histogram methods
│       ├── filtering.py       # Custom numpy convolve and OpenCV filter pipelines
│       ├── fundamentals.py    # Load/save utilities and color conversions
│       ├── metrics.py         # Full-reference quality metrics (MSE, PSNR, SSIM)
│       ├── noise.py           # Immerkaer noise estimator & noise simulators
│       └── pipeline.py        # Central decision and processing pipeline
├── app.py                     # Streamlit Interactive Web Application
├── run_restoration.py         # CLI Batch Restoration script
└── requirements.txt           # Project dependencies
```

---

## Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/ai-image-restoration.git
cd ai-image-restoration
```

### 2. Configure Virtual Environment (Recommended)
```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Usage

### Option A: Run the CLI Batch Runner
Processes all images inside `data/` and saves dashboards and a batch quality report in `data/output/`:
```bash
python run_restoration.py
```

### Option B: Start the Streamlit Web Application
Runs the interactive tuning and evaluation dashboard:
```bash
streamlit run app.py
```

---

## Pipeline Processing Flow

```mermaid
graph TD
    A[Degraded Image Input] --> B[Run Image Diagnostics]
    B --> C{Impulse Noise Detected?}
    C -- Yes --> D[Apply Median Filter]
    C -- No --> E{Gaussian Noise > Threshold?}
    D --> E
    E -- Yes --> F[Apply Bilateral Filter]
    E -- No --> G{Contrast Standard Dev < Threshold?}
    F --> G
    G -- Yes --> H[Apply Lightness-Aware CLAHE]
    G -- No --> I{Blur Detected & Noise Low?}
    H --> I
    I -- Yes --> J[Apply Unsharp Masking]
    I -- No --> K[Restored Image Output]
    J --> K
```

---
