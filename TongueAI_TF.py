"""
TongueAI - TensorFlow implementation
Classifies tongue images into cancer / precancer / normal / benign
using ResNet50 with two-phase fine-tuning.

Run on Colab with T4 GPU for best results.
"""

# -- paths --
FOLDER_PATH = 'Tongue AI Project'
DATA_PATH = './combined2'
FILE_LABELS_PATH = "./filelabels.csv"
FIGURES_PATH = './Figures'
MODELS_PATH = "./Models"

# -- hyperparams --
IMG_SIZE = 224
BATCH_SIZE = 32
PHASE1_LR = 1e-3
PHASE1_EPOCHS = 5
PHASE2_LR = 1e-4
PHASE2_EPOCHS = 15
NUM_CLASSES = 4
SEED = 420

# how many layers to unfreeze in phase 2 (last 30 ≈ conv5 block)
UNFREEZE_FROM = -30


# try mounting google drive, skip if running locally
def mount_drive():
    try:
        from google.colab import drive
        drive.mount('/content/drive')
        import os
        os.chdir(f'/content/drive/My Drive/{FOLDER_PATH}')
        print(f"Working dir: {os.getcwd()}")
    except ImportError:
        print("Not on Colab, skipping drive mount")

mount_drive()


import os
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm
import time
from collections import Counter

# gpu setup
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"GPU: {gpus[0].name}")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)
else:
    print("No GPU found, this will be slow")


# ── data loading ─────────────────────────────────────────────

def load_dataset_from_csv(csv_path, data_path):
    """Read label csv → file paths + integer labels."""
    df = pd.read_csv(csv_path)
    paths, labels, label_map = [], [], {}

    for i in range(len(df)):
        fp = os.path.join(data_path, df.iloc[i]['filepath'])
        if not os.path.exists(fp):
            continue
        paths.append(fp)
        lbl = int(df.iloc[i]['label'])
        labels.append(lbl)
        if lbl not in label_map:
            label_map[lbl] = df.iloc[i]['class']

    return paths, labels, label_map


def _imagenet_norm(img):
    """ImageNet normalization (assumes input in [0,1])."""
    mean = tf.constant([0.485, 0.456, 0.406])
    std = tf.constant([0.229, 0.224, 0.225])
    return (img - mean) / std


def parse_train(file_path, label):
    """Load + augment image for training."""
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32) / 255.0

    # random resized crop
    shape = tf.shape(img)
    h, w = shape[0], shape[1]
    min_side = tf.minimum(h, w)
    crop = tf.random.uniform(
        [], minval=tf.cast(tf.cast(min_side, tf.float32) * 0.5, tf.int32),
        maxval=min_side + 1, dtype=tf.int32
    )
    img = tf.image.random_crop(img, [crop, crop, 3])
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])

    # augmentation
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_brightness(img, 0.2)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    img = tf.image.random_saturation(img, 0.8, 1.2)
    img = tf.image.random_hue(img, 0.05)
    img = tf.clip_by_value(img, 0.0, 1.0)

    return _imagenet_norm(img), label


def parse_eval(file_path, label):
    """Load + deterministic center crop for validation."""
    img = tf.io.read_file(file_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.cast(img, tf.float32) / 255.0

    # resize shorter side → IMG_SIZE, then center crop
    shape = tf.shape(img)
    h = tf.cast(shape[0], tf.float32)
    w = tf.cast(shape[1], tf.float32)
    scale = tf.maximum(IMG_SIZE / h, IMG_SIZE / w)
    img = tf.image.resize(img, [tf.cast(h * scale, tf.int32),
                                 tf.cast(w * scale, tf.int32)])
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE, IMG_SIZE)

    return _imagenet_norm(img), label


def build_datasets(file_paths, labels):
    """70/30 train-val split with fixed seed, returns tf.data pipelines."""
    n = len(file_paths)
    rng = np.random.RandomState(SEED)
    idx = np.arange(n)
    rng.shuffle(idx)

    split = int(n * 0.7)
    tr_idx, va_idx = idx[:split], idx[split:]

    tr_paths = [file_paths[i] for i in tr_idx]
    tr_labels = [labels[i] for i in tr_idx]
    va_paths = [file_paths[i] for i in va_idx]
    va_labels = [labels[i] for i in va_idx]

    print(f"  train: {len(tr_paths)}, val: {len(va_paths)}")

    train_ds = (tf.data.Dataset.from_tensor_slices((tr_paths, tr_labels))
                .shuffle(len(tr_paths), seed=SEED)
                .map(parse_train, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    val_ds = (tf.data.Dataset.from_tensor_slices((va_paths, va_labels))
              .map(parse_eval, num_parallel_calls=tf.data.AUTOTUNE)
              .batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE))

    return train_ds, val_ds, va_paths, va_labels, tr_labels


# ── model ────────────────────────────────────────────────────

def build_model(num_classes=NUM_CLASSES, pretrained=True):
    """ResNet50 backbone + regularized classification head."""
    base = tf.keras.applications.ResNet50(
        include_top=False,
        weights='imagenet' if pretrained else None,
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling='avg'
    )
    base.trainable = False  # freeze everything initially

    model = tf.keras.Sequential([
        base,
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(256, kernel_regularizer=tf.keras.regularizers.l2(1e-4)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes),  # raw logits
    ], name='TongueAI')

    return model


def unfreeze_backbone(model, from_layer=UNFREEZE_FROM):
    """Unfreeze the last N layers of ResNet50 for fine-tuning."""
    backbone = model.layers[0]
    backbone.trainable = True
    for layer in backbone.layers[:from_layer]:
        layer.trainable = False

    n_train = sum(1 for l in backbone.layers if l.trainable)
    n_frozen = sum(1 for l in backbone.layers if not l.trainable)
    print(f"  backbone: {n_train} trainable, {n_frozen} frozen")


# ── training ─────────────────────────────────────────────────

def get_class_weights(labels):
    """Inverse frequency weighting to handle imbalance."""
    counts = Counter(labels)
    total = len(labels)
    n_cls = len(counts)
    w = {c: total / (n_cls * cnt) for c, cnt in counts.items()}
    print(f"  class weights: {w}")
    return w


def train_phase1(model, train_ds, val_ds, class_weights):
    """Phase 1: train classification head only (backbone frozen)."""
    print("\n── Phase 1: head only (backbone frozen) ──")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(PHASE1_LR),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    model.summary()

    es = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=3, restore_best_weights=True, verbose=1)

    hist = model.fit(train_ds, validation_data=val_ds, epochs=PHASE1_EPOCHS,
                     class_weight=class_weights, callbacks=[es], verbose=1)
    return hist


def train_phase2(model, train_ds, val_ds, class_weights):
    """Phase 2: unfreeze top backbone layers, fine-tune with low lr."""
    print("\n── Phase 2: fine-tune backbone (top layers unfrozen) ──")

    unfreeze_backbone(model)

    # cosine decay schedule
    steps = PHASE2_EPOCHS * len(train_ds)
    lr_sched = tf.keras.optimizers.schedules.CosineDecay(
        PHASE2_LR, steps, alpha=1e-6)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr_sched),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )

    es = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1)
    rlr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=3, min_lr=1e-7, verbose=1)

    hist = model.fit(train_ds, validation_data=val_ds, epochs=PHASE2_EPOCHS,
                     class_weight=class_weights, callbacks=[es, rlr], verbose=1)
    return hist


# ── save / load ──────────────────────────────────────────────

def save_weights(model, name="tongue_ai_tf"):
    os.makedirs(MODELS_PATH, exist_ok=True)
    p = os.path.join(MODELS_PATH, f"{name}.weights.h5")
    model.save_weights(p)
    print(f"Saved to {p}")


def load_weights(model, name="tongue_ai_tf"):
    p = os.path.join(MODELS_PATH, f"{name}.weights.h5")
    model.load_weights(p)
    print(f"Loaded from {p}")
    return model


# ── evaluation ───────────────────────────────────────────────

def predict_all(model, val_ds):
    """Run inference on entire val set, return logits and labels."""
    logits_list, labels_list = [], []
    for imgs, lbls in tqdm(val_ds, desc="eval"):
        out = model(imgs, training=False)
        logits_list.append(out.numpy())
        labels_list.append(lbls.numpy())
    return np.concatenate(logits_list), np.concatenate(labels_list)


def grouped_binary_metrics(logits, labels):
    """
    Binary evaluation: cancer+precancer vs normal+benign.
    Takes max logit per group then softmax → binary probability.
    """
    from sklearn import metrics as skm

    # max-pool each group then softmax
    g_cancer = np.max(logits[:, :2], axis=1)
    g_normal = np.max(logits[:, 2:], axis=1)
    paired = np.stack([g_cancer, g_normal], axis=1)

    e = np.exp(paired - paired.max(axis=1, keepdims=True))
    probs = e / e.sum(axis=1, keepdims=True)
    prob_cancer = probs[:, 0]

    y_true = (labels <= 1).astype(int)  # 1 if cancer/precancer
    y_pred = (prob_cancer >= 0.5).astype(int)

    acc = skm.accuracy_score(y_true, y_pred)
    prec = skm.precision_score(y_true, y_pred, zero_division=0)
    rec = skm.recall_score(y_true, y_pred, zero_division=0)
    f1 = skm.f1_score(y_true, y_pred, zero_division=0)
    fpr, tpr, _ = skm.roc_curve(y_true, prob_cancer)
    auc = skm.auc(fpr, tpr)

    print(f"[binary] acc={acc:.4f}  prec={prec:.4f}  rec={rec:.4f}  "
          f"f1={f1:.4f}  auc={auc:.4f}")

    return dict(accuracy=acc, precision=prec, recall=rec, f1=f1, auc=auc,
                fpr=fpr, tpr=tpr, y_true=y_true, y_pred=y_pred)


def four_class_report(logits, labels):
    """Print sklearn classification report for all 4 classes."""
    from sklearn import metrics as skm

    preds = np.argmax(logits, axis=1)
    names = ['cancer', 'precancer', 'normal', 'benign']

    acc = skm.accuracy_score(labels, preds)
    print(f"\n[4-class] accuracy: {acc:.4f}")
    print(skm.classification_report(labels, preds, target_names=names,
                                    zero_division=0))
    return acc


def confusion_matrix_4class(logits, labels):
    preds = np.argmax(logits, axis=1)
    mat = [[0]*NUM_CLASSES for _ in range(NUM_CLASSES)]
    for p, a in zip(preds, labels):
        mat[p][a] += 1
    return mat


def group_confusion_matrix(mat):
    """Collapse 4x4 → 2x2 (cancer+precancer vs normal+benign)."""
    g = [[0, 0], [0, 0]]
    for i in range(len(mat)):
        for j in range(len(mat[i])):
            g[i // 2][j // 2] += mat[i][j]
    return g


# ── plotting ─────────────────────────────────────────────────

def plot_roc(fpr, tpr, save_path=None):
    plt.figure()
    plt.plot(fpr, tpr, label='our model')
    plt.plot([0, 1], [0, 1], '--', label='random')
    plt.axis('square')
    plt.title('ROC Curve')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")
    plt.close()


def plot_confusion(matrix, names, title='Confusion Matrix', save_path=None):
    import seaborn as sn
    df = pd.DataFrame(matrix, index=names, columns=names)
    plt.figure()
    sn.heatmap(df, annot=True, fmt='d')
    plt.xlabel('actual')
    plt.ylabel('predicted')
    plt.title(title)
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")
    plt.close()


def plot_history(histories, save_path=None):
    """Merge training histories from both phases and plot."""
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        acc.extend(h.history['accuracy'])
        val_acc.extend(h.history['val_accuracy'])
        loss.extend(h.history['loss'])
        val_loss.extend(h.history['val_loss'])

    epochs = range(1, len(acc) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5))

    a1.plot(epochs, acc, label='train')
    a1.plot(epochs, val_acc, label='val')
    a1.axvline(PHASE1_EPOCHS, color='gray', ls='--', alpha=0.5, label='phase2 start')
    a1.set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy')
    a1.legend()

    a2.plot(epochs, loss, label='train')
    a2.plot(epochs, val_loss, label='val')
    a2.axvline(PHASE1_EPOCHS, color='gray', ls='--', alpha=0.5, label='phase2 start')
    a2.set(title='Loss', xlabel='Epoch', ylabel='Loss')
    a2.legend()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved {save_path}")
    plt.close()


# ── main ─────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  TongueAI — TensorFlow (two-phase fine-tuning)")
    print("=" * 50)

    # load data
    print("\nLoading dataset...")
    file_paths, labels, label_map = load_dataset_from_csv(FILE_LABELS_PATH, DATA_PATH)
    print(f"  {len(file_paths)} images, classes: {label_map}")

    train_ds, val_ds, _, _, train_labels = build_datasets(file_paths, labels)

    # class weights for imbalance
    print("\nClass weights:")
    cw = get_class_weights(train_labels)

    # build model
    print("\nBuilding model...")
    model = build_model(NUM_CLASSES, pretrained=True)

    # phase 1: head only
    t0 = time.time()
    h1 = train_phase1(model, train_ds, val_ds, cw)

    # phase 2: fine-tune top layers
    h2 = train_phase2(model, train_ds, val_ds, cw)
    print(f"\nTotal training: {time.time() - t0:.1f}s")

    # save
    save_weights(model)

    # evaluate
    print("\nEvaluating...")
    logits, gt = predict_all(model, val_ds)

    four_class_report(logits, gt)
    res = grouped_binary_metrics(logits, gt)

    mat = confusion_matrix_4class(logits, gt)
    gmat = group_confusion_matrix(mat)
    print(f"\n4-class CM: {mat}")
    print(f"grouped CM: {gmat}")

    # save figures
    os.makedirs(FIGURES_PATH, exist_ok=True)

    plot_roc(res['fpr'], res['tpr'],
             os.path.join(FIGURES_PATH, 'ROC_Curve_TF.png'))

    plot_confusion(mat, ['cancer', 'precancer', 'normal', 'benign'],
                   'Confusion Matrix (4-class)',
                   os.path.join(FIGURES_PATH, 'confusion_matrix_4class_TF.png'))

    plot_confusion(gmat, ['pre/cancer', 'normal/benign'],
                   'Grouped Confusion Matrix',
                   os.path.join(FIGURES_PATH, 'confusion_matrix_grouped_TF.png'))

    plot_history([h1, h2],
                 os.path.join(FIGURES_PATH, 'training_history_TF.png'))

    print("\nDone!")


if __name__ == '__main__':
    main()
