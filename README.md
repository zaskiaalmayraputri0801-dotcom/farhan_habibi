

## Malaysian Sign Language Detection using Mediapipe

This project is aimed at detecting and recognizing Malaysian Sign Language (BIM) gestures using the Mediapipe library. The project is implemented in Python.
![All gestures covered by project](images/allGestures.png)

### Requirements

To run this project, you will need the following dependencies:

- Python 3.6 or higher
- Mediapipe library
- OpenCV library
- Numpy library

### Installation

1. Install Python 3.6 or higher on your system.
2. Install the Mediapipe library using the following command:

   ```
   pip install mediapipe
   ```

3. Install the OpenCV library using the following command:

   ```
   pip install opencv-python
   ```

4. Install the Numpy library using the following command:

   # Farhan Malaysian Sign Language — Keypoint extraction & simple classifier

   This repository provides a compact pipeline to:
   - extract hand keypoints using MediaPipe,
   - store them in a CSV dataset (`keypoint.csv`),
   - train a small classifier (Keras or scikit-learn fallback), and
   - run inference on CSV rows or images (single or batch).

   This is a practical starter kit for building a Malaysian Sign Language recognizer from images.

   ---

   ## Quick links

   - Keypoint extractor: `dataset_keypoint_generation.py`
   - Training script: `train_model.py`
   - Inference (single/csv/batch/image): `predict.py`
   - Dataset: `keypoint.csv`
   - Annotated predictions: `predictions/annotated/`

   ---

   ## Getting started (Windows PowerShell)

   1) Install dependencies

   ```powershell
   python -m pip install -r requirements.txt
   ```

   2) Prepare images

   - Put images under `images/data/` one of two ways:
      - Per-label folders: `images/data/I_LOVE_YOU/*.jpg` (folder names use underscores instead of spaces), or
      - Place named images directly: `images/data/A.jpg`, `images/data/AMIN.jpg`, etc.

   3) Extract keypoints

   ```powershell
   python .\dataset_keypoint_generation.py
   ```

   - Creates or appends to `keypoint.csv`. The CSV header is `label,kp0..kp41,source_image` (42 keypoint values for 21 landmarks × 2).
   - The extractor is idempotent: it records `source_image` and label+keypoint signatures and will skip duplicates on repeated runs.

   4) Train a model

   - Recommended (TensorFlow/Keras):

   ```powershell
   python .\train_model.py --csv keypoint.csv --epochs 30 --batch_size 16 --model_out model.h5
   ```

   - If TensorFlow isn't available, `train_model.py` automatically falls back to scikit-learn and saves `model.joblib` plus `model.joblib.labels.json`.
   - After Keras training the script writes `model.labels.json` next to your `.h5` file so inference maps indices back to labels.

   5) Predict

   - Single image prediction:

   ```powershell
   python .\predict.py --model model.joblib --image images/data/A.jpg
   ```

   - Single CSV row (0-based index):

   ```powershell
   python .\predict.py --model model.joblib --csv-row keypoint.csv 0
   ```

   - Batch predict CSV (writes predictions to CSV):

   ```powershell
   python .\predict.py --model model.joblib --csv-batch keypoint.csv --out predictions.csv
   ```

   - Batch predict images (folder) and save annotated images:

   ```powershell
   python .\predict.py --model model.joblib --image-folder images/data --out image_preds.csv --annotate
   ```

   The `--annotate` option saves labeled copies into `predictions/annotated/`.

   ---

   ## File overview

   - `dataset_keypoint_generation.py` — scan `images/data/`, extract MediaPipe hand keypoints, preprocess and append to `keypoint.csv`. Supports per-label folders and root-level images. Skips duplicates.
   - `train_model.py` — loads `keypoint.csv`, performs a stratified train/val split, trains a small MLP. Uses TensorFlow/Keras if available; otherwise falls back to scikit-learn. Saves model and `*.labels.json`.
   - `predict.py` — inference utility supporting single CSV row, CSV batch, single image, and image-folder batch. Supports `--annotate` to save labeled images.
   - `keypoint.csv` — main dataset (label + kp0..kp41 + source_image).
   - `predictions/annotated/` — saved annotated images after running `predict.py --annotate`.

   ---

   ## Tips & troubleshooting

   - If MediaPipe fails with protobuf or TF import errors, ensure your environment matches the versions in `requirements.txt` and reinstall with pip if necessary.
   - If `train_model.py` falls back to scikit-learn, you'll get `model.joblib` and `model.joblib.labels.json`. These are compatible with `predict.py`.
   - The dataset currently uses 42 numeric features per row. If your images produce no hand detections, the extractor will skip them (check for many `unable to read image` or `No hand landmarks detected` messages).
   - For reliable models, collect balanced data per label (target ≥100 images per class for a basic classifier). Use varied backgrounds, lighting, and hand positions.

   ---

   ## Next improvements (available on request)

   - Annotate around the detected hand instead of top-left text placement.
   - Parallelize image batch inference for speed.
   - Add a webcam demo (real-time inference) and a small GUI.
   - Improve model training: class-weighting, augmentation, larger MLP or CNN.

   ---

   If you'd like, I can implement any of the above next (annotated bounding boxes, parallel batch processing, or webcam demo). Tell me which one and I'll add it.

