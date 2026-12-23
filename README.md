# COVID-19 Chest X-Ray Grad-CAM MATLAB Dashboard

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white) ![ONNX](https://img.shields.io/badge/ONNX-Opset%2013-005CED) ![MATLAB](https://img.shields.io/badge/MATLAB-R2022b%2B-0076A8) ![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

> **Educational and research prototype only. Not intended for clinical diagnosis, treatment decisions, or patient care.**

A four-class chest X-ray classification prototype with a Google Colab training notebook and a standalone MATLAB `uifigure` dashboard. The notebook preprocesses images with CLAHE, trains a flat Functional DenseNet-121, and exports a float32 ONNX model at Opset 13. MATLAB loads the model, shows the enhanced scan and an explainability heatmap, and reports simple heatmap telemetry.

## System Overview

```mermaid
flowchart LR
    A[Google Colab GPU training<br/>OpenCV CLAHE + TensorFlow/Keras] --> B[Flat Functional DenseNet-121<br/>FP32 ONNX, Opset 13]
    B --> C[Offline MATLAB uifigure dashboard]
    C --> D[Four-class probabilities]
    C --> E[Grad-CAM / activation-map fallback]
    C --> F[Clinical-style telemetry<br/>threshold, opacity, severity, quadrant]
```

## Visual Demo

The screenshots below show the MATLAB dashboard before a scan is loaded, then the displayed COVID-19 and Normal example runs.

| Dashboard ready state | COVID-19 case | Normal case |
| --- | --- | --- |
| ![MATLAB dashboard ready state before loading a scan](docs/dashboard_ready_state.png) | ![MATLAB dashboard showing the COVID-19 example case](docs/dashboard_covid_case.png) | ![MATLAB dashboard showing the Normal example case](docs/dashboard_normal_case.png) |

### Dashboard Case Studies

These are the values visible in the included GUI screenshots. They describe those displayed runs and are not estimates of overall test-set performance.

| Screenshot | Displayed prediction | Confidence | Opacity ratio | Severity | Primary anomaly zone |
| --- | --- | ---: | ---: | --- | --- |
| [`dashboard_covid_case.png`](docs/dashboard_covid_case.png) | COVID-19 | 99.9% | 45.0% active area | Severe / Diffuse Involvement | Lower Left Lung Lobe (Image Right) |
| [`dashboard_normal_case.png`](docs/dashboard_normal_case.png) | Normal | 96.7% | 9.0% active area | Moderate Regional Involvement | Upper Right Lung Lobe (Image Left) |

The notebook's aggregate test-set metrics remain **not saved**; these two GUI cases do not replace them. The notebook has no saved plot image outputs. Two small sample scans are also included in [`sample_images/`](sample_images/): `COVID-1008.png` and `Normal-1.png`.

## Key Engineering Highlights

### Cross-platform CLAHE

Both sides resize grayscale images to 224 × 224, enhance contrast, replicate grayscale to RGB, and scale to `[0, 1]`. The library parameters differ; MATLAB's `ClipLimit` does not guarantee pixel-identical output to OpenCV's `clipLimit`.

| Stage | Python / OpenCV notebook | MATLAB dashboard |
| --- | --- | --- |
| Resize | `cv2.resize(img, (224, 224))` | `imresize(grayImg, [224, 224])` |
| CLAHE tile grid | `tileGridSize=(8, 8)` | `NumTiles=[8 8]` |
| CLAHE clip setting | `clipLimit=2.0` | `ClipLimit=0.01` |
| Channels and scale | grayscale → RGB, float32 `/255.0` | grayscale replicated to RGB, `double(...)/255`, then `single` |

### Flat DenseNet-121 graph

The notebook connects the classification head directly to `DenseNet121(include_top=False).output`: global average pooling, batch normalization, dropout 0.3, a 128-unit ReLU dense layer, then a four-class float32 softmax. The flat Functional graph is intended to keep the final spatial backbone feature accessible after ONNX import. The notebook trains the head for up to 4 epochs, then unfreezes eligible layers among the final 30 backbone layers and fine-tunes for up to 6 epochs.

### ONNX and Grad-CAM

The exported input is named `xray_input` with shape `[batch, 224, 224, 3]`; export requests ONNX Opset 13 and float32 weights/outputs. MATLAB imports with `InputDataFormats='BSSC'` and `OutputDataFormats='BC'`, then wraps the image tensor as `SSCB` for inference. The target-layer search prefers `relu_1_Relu` / `relu_1`, then `conv5_block16_concat`, then a layer before `gap_layer`, and finally a positional fallback. If MATLAB `gradCAM` errors, the app falls back to a positive feature-activation average. That fallback is an activation map, not gradient-weighted Grad-CAM.

### XAI telemetry and input guard

The app warns when the mean absolute red/green channel difference exceeds 15 for RGB inputs. It thresholds the normalized heatmap at `0.60`, reports the fraction of active pixels as the opacity ratio, and assigns heuristic bands: `<8%` mild/focal, `<22%` moderate/regional, otherwise severe/diffuse. It estimates a quadrant from the mean coordinates of active pixels, splitting at row and column 112. These values are visualization heuristics, not validated clinical measurements.

## Evaluation Results

The copied notebook contains split counts and training configuration, but no saved test classification report, confusion matrix, aggregate accuracy, macro/weighted F1, or per-class precision/recall/F1. No GUI validation screenshots were found, so the two case-study predictions cannot be independently reported here.

| Item | Result available in saved notebook |
| --- | --- |
| Indexed source images | 21,165 |
| Per-class cap | At most 2,000 per class, sampled with `random_state=42` |
| Balanced subset total | 7,345 (as printed by the saved split output) |
| Train / validation / test | 5,876 / 734 / 735 |
| Overall accuracy | Not saved |
| Macro / weighted F1 | Not saved |
| Per-class precision / recall / F1 | Not saved |
| Confusion matrix / training curves | No saved plot outputs |

The split totals are reported exactly as recorded by the notebook output. Re-running the notebook may produce different counts if the downloaded dataset version has changed.

## Repository Structure

```text
.
├── docs/                         # Optional generated plots / screenshots
├── matlab/
│   └── COVID_XRay_Online_App.m
├── models/
│   └── covid_densenet121.onnx
├── notebooks/
│   └── train_densenet121_onnx.ipynb
├── sample_images/
│   ├── COVID-1008.png
│   └── Normal-1.png
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Quick Start

### MATLAB Desktop (R2022b or newer)

Required products: Image Processing Toolbox, Deep Learning Toolbox, and **Deep Learning Toolbox Converter for ONNX Model Format**. Open `matlab/COVID_XRay_Online_App.m` and run `COVID_XRay_Online_App`. The app checks the current folder, its own script folder, and the sibling `models/` folder for `covid_densenet121.onnx`; if none is found, it opens a file picker. Choose an image from `sample_images/` when prompted.

Verify that the ONNX converter is available in the MATLAB Command Window:

```matlab
which importNetworkFromONNX
```

If MATLAB reports it cannot find the function, install the converter add-on through Home → Add-Ons → Get Add-Ons.

### MATLAB Online

Upload the `.m` file, ONNX model, and desired sample images to MATLAB Drive. Run the app from the Files panel. The model finder checks the current folder and script folder; otherwise, use the file picker to select the uploaded ONNX file. Toolbox and converter availability can depend on the MATLAB Online entitlement.

### Reproduce training in Google Colab

1. Open [`notebooks/train_densenet121_onnx.ipynb`](notebooks/train_densenet121_onnx.ipynb) in Colab with a GPU runtime.
2. Install notebook packages with `pip install -r requirements.txt` if they are not already available.
3. Run the cells in order. The notebook downloads the Kaggle dataset via `kagglehub`, caps each class at 2,000 images, creates a stratified 80/10/10 split, pre-bakes OpenCV CLAHE, and trains in two stages.
4. The final cell exports `/content/covid_densenet121.onnx` with Opset 13 and triggers a download.

The saved notebook output lists train/validation/test sizes of 5,876/734/735. It does not contain saved test metrics; rerun evaluation to produce them.

## Dataset Citation

The notebook downloads the **COVID-19 Radiography Database** from [Kaggle](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database). Cite the dataset papers by Chowdhury et al. and Rahman et al. as listed by the dataset maintainers. See the [dataset record](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) and the [IEEE Access paper DOI](https://doi.org/10.1109/ACCESS.2020.3010287). Review the dataset's current terms before reuse.

## Credits

Built by Deon Lukose Shince with Group 3 teammates Anchal Ajith, Herald Joe Justin, Joann Jose, Johaan A Thomas, and Shahanamol KS, Department of ECE, Muthoot Institute of Technology and Science (MITS).
