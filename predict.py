import os
import argparse
import numpy as np
import pandas as pd
import json

from pathlib import Path

def load_sklearn_artifact(path):
    import joblib
    data = joblib.load(path)
    # expected keys: model, scaler, labels
    if not all(k in data for k in ('model', 'scaler', 'labels')):
        raise ValueError('joblib file does not contain expected keys: model, scaler, labels')
    return data['model'], data['scaler'], data['labels']

def load_keras_model(path):
    from tensorflow import keras
    return keras.models.load_model(path)


# Reuse preprocessing code from the extractor to ensure parity
def import_preprocessing_from_extractor():
    # Import functions from dataset_keypoint_generation.py
    import importlib.util
    spec = importlib.util.spec_from_file_location('extractor', os.path.join(os.path.dirname(__file__), 'dataset_keypoint_generation.py'))
    extractor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extractor)
    return extractor.calc_landmark_list, extractor.pre_process_landmark, extractor.mp_hands


def image_to_keypoints(image_path, calc_landmark_list, pre_process_landmark, mp_hands):
    import cv2
    import mediapipe as mp

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError('Unable to read image: ' + image_path)
    image = cv2.flip(img, 1)
    with mp_hands.Hands(static_image_mode=True, max_num_hands=2, min_detection_confidence=0.5) as hands:
        results = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.multi_hand_landmarks:
            raise ValueError('No hand landmarks detected in image: ' + image_path)
        # use first detected hand
        hand_landmarks = results.multi_hand_landmarks[0]
        landmark_list = calc_landmark_list(image, hand_landmarks)
        pre = pre_process_landmark(landmark_list)
        # return both the preprocessed vector and the raw pixel landmark list
        return np.array(pre, dtype='float32'), landmark_list


def predict_single(model_path, x, labels_map=None):
    # x: 1d or 2d numpy array (1 x features)
    x = np.asarray(x, dtype='float32')
    if x.ndim == 1:
        x = x.reshape(1, -1)

    if model_path.endswith('.joblib') or model_path.endswith('.pkl'):
        model, scaler, labels = load_sklearn_artifact(model_path)
        x_s = scaler.transform(x)
        pred_idx = int(model.predict(x_s)[0])
        prob = None
        if hasattr(model, 'predict_proba'):
            prob = float(model.predict_proba(x_s).max())
        label = labels[pred_idx]
        return label, prob
    else:
        # Keras
        keras_model = load_keras_model(model_path)
        probs = keras_model.predict(x)
        idx = int(np.argmax(probs, axis=1)[0])
        prob = float(np.max(probs))
        label = None
        # load labels.json if present
        labels_json = Path(model_path).with_suffix('.labels.json')
        if labels_json.exists():
            with open(labels_json, 'r', encoding='utf-8') as f:
                labels_list = json.load(f)
            label = labels_list[idx]
        else:
            label = str(idx)
        return label, prob


def batch_predict_csv(model_path, csv_path, out_csv=None):
    df = pd.read_csv(csv_path)
    kp_cols = [c for c in df.columns if c.startswith('kp')]
    X = df[kp_cols].values.astype('float32')
    preds = []
    for i in range(X.shape[0]):
        label, prob = predict_single(model_path, X[i:i+1])
        preds.append({'row': i, 'pred': label, 'confidence': prob})
    out_df = pd.DataFrame(preds)
    if out_csv:
        out_df.to_csv(out_csv, index=False)
        print('Batch predictions written to:', out_csv)
    return out_df


def batch_predict_images(model_path, image_folder, recursive=False):
    calc_landmark_list, pre_process_landmark, mp_hands = import_preprocessing_from_extractor()
    images = []
    for root, _, files in os.walk(image_folder):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(root, f))
        if not recursive:
            break
    results = []
    for img in images:
        try:
            kp, landmarks = image_to_keypoints(img, calc_landmark_list, pre_process_landmark, mp_hands)
            label, prob = predict_single(model_path, kp)
            results.append({'image': img, 'pred': label, 'confidence': prob, 'landmarks': landmarks})
        except Exception as e:
            results.append({'image': img, 'pred': None, 'confidence': None, 'error': str(e), 'landmarks': None})
    return pd.DataFrame(results)


def annotate_and_save(image_path, label, confidence, out_dir, landmarks=None):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError('Unable to read image for annotation: ' + image_path)

    h_img, w_img = img.shape[:2]

    # compute bounding box from landmarks if available
    if landmarks:
        xs = [p[0] for p in landmarks]
        ys = [p[1] for p in landmarks]
        x_min = max(0, min(xs))
        x_max = min(w_img - 1, max(xs))
        y_min = max(0, min(ys))
        y_max = min(h_img - 1, max(ys))
        # expand box slightly
        pad_x = int((x_max - x_min) * 0.15) + 8
        pad_y = int((y_max - y_min) * 0.15) + 8
        x1 = max(0, x_min - pad_x)
        y1 = max(0, y_min - pad_y)
        x2 = min(w_img - 1, x_max + pad_x)
        y2 = min(h_img - 1, y_max + pad_y)
        # draw bounding box
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
        text_x = x1
        text_y = max(20, y1 - 10)
    else:
        # fallback to top-left text
        text_x, text_y = 10, 30

    text = f'{label} ({confidence:.2f})' if confidence is not None else str(label)
    # draw label background
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    pad = 6
    cv2.rectangle(img, (text_x - pad, text_y - h - pad), (text_x + w + pad, text_y + pad), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, text, (text_x, text_y), font, scale, (0, 255, 0), thickness, cv2.LINE_AA)

    base = os.path.basename(image_path)
    out_path = os.path.join(out_dir, base)
    cv2.imwrite(out_path, img)
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='model.joblib', help='Path to model (.joblib or .h5)')
    sub = parser.add_mutually_exclusive_group(required=True)
    sub.add_argument('--csv-row', nargs=2, metavar=('CSV', 'ROW'), help='Predict single CSV row: CSV PATH and 0-based ROW index')
    sub.add_argument('--csv-batch', metavar='CSV', help='Predict on entire CSV and return DataFrame')
    sub.add_argument('--image', metavar='IMAGE', help='Predict on a single image path')
    sub.add_argument('--image-folder', metavar='FOLDER', help='Predict on all images in a folder')
    parser.add_argument('--out', metavar='OUT', help='Output CSV path for batch mode')
    parser.add_argument('--recursive', action='store_true', help='Recurse into subfolders when using --image-folder')
    parser.add_argument('--annotate', action='store_true', help='When using --image-folder, save annotated images to predictions/annotated/')
    args = parser.parse_args()

    model_path = args.model
    if args.csv_row:
        csv_path, row = args.csv_row
        row = int(row)
        df = pd.read_csv(csv_path)
        kp_cols = [c for c in df.columns if c.startswith('kp')]
        X = df[kp_cols].values.astype('float32')
        label, prob = predict_single(model_path, X[row:row+1])
        if prob is not None:
            print(f'Predicted label: {label} (confidence: {prob:.4f})')
        else:
            print(f'Predicted label: {label}')
    elif args.csv_batch:
        out_df = batch_predict_csv(model_path, args.csv_batch, out_csv=args.out)
        print(out_df)
    elif args.image:
        calc_landmark_list, pre_process_landmark, mp_hands = import_preprocessing_from_extractor()
        kp = image_to_keypoints(args.image, calc_landmark_list, pre_process_landmark, mp_hands)
        label, prob = predict_single(model_path, kp)
        if prob is not None:
            print(f'Predicted label: {label} (confidence: {prob:.4f})')
        else:
            print(f'Predicted label: {label}')
    elif args.image_folder:
        out = batch_predict_images(model_path, args.image_folder, recursive=args.recursive)
        if args.annotate:
            out_dir = os.path.join('predictions', 'annotated')
            # annotate images and add column
            annotated_paths = []
            for row in out.itertuples():
                try:
                    p = annotate_and_save(row.image, row.pred if row.pred is not None else 'None', row.confidence if 'confidence' in out.columns else None, out_dir)
                except Exception as e:
                    p = None
                annotated_paths.append(p)
            out['annotated_path'] = annotated_paths

        if args.out:
            out.to_csv(args.out, index=False)
            print('Written predictions to:', args.out)
        else:
            print(out)


if __name__ == '__main__':
    main()
