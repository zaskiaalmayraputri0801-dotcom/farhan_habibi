# Data collection plan & folder structure

This document explains how to capture, organize, and verify images for training the Malaysian Sign Language classifier.

Folder layout
```
images/
  data/
    A.jpg
    B.jpg
    I_LOVE_YOU.jpg
    AMIN/
      img001.jpg
      img002.jpg
    A/
      person1_001.jpg
      person2_001.jpg
```

Guidelines
- Per-label folders are recommended: `images/data/<LABEL_FOLDER>/*` where `<LABEL_FOLDER>` is label name with spaces replaced by underscores (e.g. `I_LOVE_YOU`).
- Root-level named images are accepted too: `images/data/A.jpg` maps to label `A`.
- Use JPEG or PNG filenames (extensions `.jpg`, `.jpeg`, `.png`).

Target counts and balance
- Aim for at least 100 images per label for a basic classifier. Fewer samples will produce overfitting and poor generalization.
- Balance classes as much as possible. If some labels are rare, consider data augmentation.

Capture checklist (per image)
- Hand in frame and fully visible.
- Clear lighting (avoid strong shadows over the hand).
- Multiple backgrounds (room, table, outdoors) to improve robustness.
- Different hand orientations and slight rotations.
- Include left/right handedness examples if the sign varies.

Naming and provenance
- Keep filenames meaningful and unique. Using `person_label_001.jpg` or timestamps helps.
- The extractor records `source_image` into `keypoint.csv` so provenance is preserved.

Quality control
- Periodically run `dataset_keypoint_generation.py` and then `python count_keypoints.py` (if present) or inspect `keypoint.csv` to verify per-label counts.
- Use `predict.py --image-folder ... --annotate` to visually verify predictions and annotations.

Augmentation suggestions
- Geometric: small rotations (-20..20 degrees), small scaling, horizontal flips (if sign invariant), slight translations.
- Photometric: brightness/contrast jitter, small blur, color jitter.
- Apply augmentation during training rather than pre-saving unless you need many samples on disk.

Capture workflow (minimum)
1. Create per-label folders: `mkdir images\data\A` etc.
2. Collect photos and save to correct folders.
3. Run:
   ```powershell
   python .\dataset_keypoint_generation.py
   ```
4. Inspect `keypoint.csv` and run quick training: `python .\train_model.py --csv keypoint.csv --epochs 10 --batch_size 16 --model_out model.h5`
5. Run visual verification: `python .\predict.py --model model.joblib --image-folder images/data --annotate`

Notes
- If many images fail to detect hands, inspect a few raw images and verify hands are clearly visible. MediaPipe may fail when hands are occluded or outside the frame.
