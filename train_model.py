import os
import argparse
import numpy as np
import pandas as pd
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
try:
    import seaborn as sns  # type: ignore
    HAS_SEABORN = True
except Exception:
    HAS_SEABORN = False

# Try using TensorFlow Keras. If unavailable, fall back to scikit-learn's MLPClassifier.
USE_TF = False
try:
    import tensorflow as tf
    if hasattr(tf, 'keras'):
        keras = tf.keras
        layers = keras.layers
        USE_TF = True
    else:
        raise ImportError('tensorflow has no attribute keras')
except Exception:
    USE_TF = False
    try:
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        import joblib
        SKLEARN_AVAILABLE = True
    except Exception:
        SKLEARN_AVAILABLE = False


def load_keypoints(csv_path):
    df = pd.read_csv(csv_path)
    # find kp columns (kp0..kpN)
    kp_cols = [c for c in df.columns if c.startswith('kp')]
    if len(kp_cols) == 0:
        raise ValueError('No keypoint columns (kp0...) found in CSV: ' + csv_path)
    X = df[kp_cols].values.astype('float32')
    y = df['label'].astype(str).values
    return X, y, kp_cols


def stratified_split(X, y, val_ratio=0.2, seed=1234):
    np.random.seed(seed)
    labels, counts = np.unique(y, return_counts=True)
    train_idx = []
    val_idx = []
    for lbl in labels:
        idx = np.where(y == lbl)[0]
        if len(idx) == 0:
            continue
        np.random.shuffle(idx)
        n_val = max(1, int(len(idx) * val_ratio)) if len(idx) > 1 else 0
        if n_val == 0:
            train_idx.extend(idx.tolist())
        else:
            val_idx.extend(idx[:n_val].tolist())
            train_idx.extend(idx[n_val:].tolist())
    # fallback if val empty
    if len(val_idx) == 0:
        n_total = X.shape[0]
        perm = np.random.permutation(n_total)
        n_val = max(1, int(n_total * val_ratio))
        val_idx = perm[:n_val].tolist()
        train_idx = perm[n_val:].tolist()
    return (
        X[np.array(train_idx)],
        y[np.array(train_idx)],
        X[np.array(val_idx)],
        y[np.array(val_idx)],
    )


def build_tf_model(input_dim, num_classes):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def build_sklearn_model(hidden_layer_sizes=(128, 64), max_iter=200, random_state=0):
    # Use a reasonably small MLP from scikit-learn
    model = MLPClassifier(hidden_layer_sizes=hidden_layer_sizes, activation='relu',
                          solver='adam', max_iter=max_iter, random_state=random_state)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', default='keypoint.csv', help='Path to keypoint CSV')
    parser.add_argument('--model_out', default='model.h5', help='Path to save Keras model')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError('CSV not found: ' + args.csv)

    print('Loading:', args.csv)
    X, y, kp_cols = load_keypoints(args.csv)
    print('Num samples:', X.shape[0], 'Num features:', X.shape[1])

    # encode labels
    labels = np.unique(y)
    label2idx = {l: i for i, l in enumerate(labels)}
    y_idx = np.array([label2idx[v] for v in y])
    num_classes = len(labels)
    if num_classes < 2:
        raise ValueError('Need at least 2 classes to train; found: %d' % num_classes)

    # split stratified
    X_train, y_train, X_val, y_val = stratified_split(X, y_idx, val_ratio=args.val_ratio, seed=args.seed)
    print('Train samples:', X_train.shape[0], 'Val samples:', X_val.shape[0])

    artifacts_dir = 'artifacts'
    os.makedirs(artifacts_dir, exist_ok=True)

    if USE_TF:
        print('Using TensorFlow / Keras for training')
        # one-hot
        y_train_cat = keras.utils.to_categorical(y_train, num_classes)
        y_val_cat = keras.utils.to_categorical(y_val, num_classes)

        model = build_tf_model(X.shape[1], num_classes)
        model.summary()

        callbacks = [
            keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(args.model_out, save_best_only=True, monitor='val_loss')
        ]

        history = model.fit(
            X_train,
            y_train_cat,
            validation_data=(X_val, y_val_cat),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            verbose=2
        )

        # ensure model is saved (ModelCheckpoint already saved best)
        if not os.path.exists(args.model_out):
            model.save(args.model_out)

        # save labels mapping to JSON alongside the model so inference can map indices -> labels
        labels_out = os.path.splitext(args.model_out)[0] + '.labels.json'
        with open(labels_out, 'w', encoding='utf-8') as f:
            json.dump(labels.tolist(), f, ensure_ascii=False, indent=2)

        # evaluate on validation set
        val_preds = np.argmax(model.predict(X_val), axis=1)
        report = classification_report(y_val, val_preds, target_names=labels.tolist(), output_dict=True)
        report_path = os.path.join(artifacts_dir, 'classification_report_val.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)

        # confusion matrix
        cm = confusion_matrix(y_val, val_preds)
        cm_csv = os.path.join(artifacts_dir, 'confusion_matrix_val.csv')
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(cm_csv)
        # plot
        plt.figure(figsize=(10, 8))
        if HAS_SEABORN:
            sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
        else:
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.colorbar()
            tick_marks = np.arange(len(labels))
            plt.xticks(tick_marks, labels, rotation=90)
            plt.yticks(tick_marks, labels)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, format(cm[i, j], 'd'), ha='center', va='center', color='white')
        plt.ylabel('True')
        plt.xlabel('Pred')
        cm_png = os.path.join(artifacts_dir, 'confusion_matrix_val.png')
        plt.tight_layout()
        plt.savefig(cm_png)

        # save training history
        hist_path = os.path.join(artifacts_dir, 'history.json')
        with open(hist_path, 'w', encoding='utf-8') as f:
            json.dump(history.history, f, indent=2)
        # plot history
        plt.figure()
        plt.plot(history.history.get('loss', []), label='loss')
        plt.plot(history.history.get('val_loss', []), label='val_loss')
        plt.legend()
        plt.savefig(os.path.join(artifacts_dir, 'loss_plot.png'))

        print('Training complete. Model saved to:', args.model_out)
        print('Labels saved to:', labels_out)
        print('Artifacts saved to:', artifacts_dir)
    else:
        print('TensorFlow/Keras not available. Trying scikit-learn MLP as fallback.')
        if not SKLEARN_AVAILABLE:
            raise RuntimeError('Neither TensorFlow/Keras nor scikit-learn are available in this Python environment.')

        # scale features
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_val_s = scaler.transform(X_val)

        clf = build_sklearn_model(max_iter=max(200, args.epochs))
        clf.fit(X_train_s, y_train)

        # evaluate
        train_acc = clf.score(X_train_s, y_train)
        val_acc = clf.score(X_val_s, y_val)
        print(f'Trained sklearn MLP. Train acc: {train_acc:.4f}, Val acc: {val_acc:.4f}')

        # classification report and confusion matrix
        y_val_pred = clf.predict(X_val_s)
        report = classification_report(y_val, y_val_pred, target_names=labels.tolist(), output_dict=True)
        report_path = os.path.join(artifacts_dir, 'classification_report_val.json')
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)

        cm = confusion_matrix(y_val, y_val_pred)
        cm_csv = os.path.join(artifacts_dir, 'confusion_matrix_val.csv')
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(cm_csv)
        plt.figure(figsize=(10, 8))
        if HAS_SEABORN:
            sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
        else:
            plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.colorbar()
            tick_marks = np.arange(len(labels))
            plt.xticks(tick_marks, labels, rotation=90)
            plt.yticks(tick_marks, labels)
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, format(cm[i, j], 'd'), ha='center', va='center', color='white')
        plt.ylabel('True')
        plt.xlabel('Pred')
        cm_png = os.path.join(artifacts_dir, 'confusion_matrix_val.png')
        plt.tight_layout()
        plt.savefig(cm_png)

        # save model + scaler + label encoder mapping
        out_joblib = args.model_out if args.model_out.endswith('.joblib') or args.model_out.endswith('.pkl') else (os.path.splitext(args.model_out)[0] + '.joblib')
        joblib.dump({'model': clf, 'scaler': scaler, 'labels': labels}, out_joblib)
        # also write labels.json for consistency
        labels_out = os.path.splitext(out_joblib)[0] + '.labels.json'
        with open(labels_out, 'w', encoding='utf-8') as f:
            json.dump(labels.tolist(), f, ensure_ascii=False, indent=2)
        print('Sklearn model saved to:', out_joblib)
        print('Labels saved to:', labels_out)
        print('Artifacts saved to:', artifacts_dir)


if __name__ == '__main__':
    main()
