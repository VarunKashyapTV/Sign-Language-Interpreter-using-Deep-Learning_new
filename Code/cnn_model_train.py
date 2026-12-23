import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pickle
import shutil
import time
from collections import Counter

import numpy as np
from tensorflow.keras import backend as K
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Dropout, Input, LSTM
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.utils import to_categorical

from hand_features import expand_window

MODEL_FILE = "gesture_lstm_mp.keras"
HAND = 63                 # features per hand; the last two numbers (126, 127) are the wrist offset
AUG_COPIES = 2            # extra randomly-perturbed copies of the training set


def load(name):
    with open(name, "rb") as f:
        return pickle.load(f)


def augment(x, rng):
    """Randomly perturbed copy of x (N, T, 128): small rotation, hand-size change,
    landmark jitter, and 1-3 'missed' frames where the previous frame is held."""
    x = x.copy()
    n, t, _ = x.shape
    present = (x != 0).astype(np.float32)                    # empty hand slots stay exactly zero

    ang = rng.uniform(-0.2, 0.2, size=(n, 1, 1)).astype(np.float32)    # about +-11 degrees
    c, s = np.cos(ang), np.sin(ang)
    for o in (0, HAND):
        px, py = x[:, :, o:o + HAND:3].copy(), x[:, :, o + 1:o + HAND:3].copy()
        x[:, :, o:o + HAND:3] = c * px - s * py
        x[:, :, o + 1:o + HAND:3] = s * px + c * py
    ox, oy = x[:, :, 126:127].copy(), x[:, :, 127:128].copy()
    x[:, :, 126:127] = c * ox - s * oy
    x[:, :, 127:128] = s * ox + c * oy

    x[:, :, :126] *= rng.uniform(0.9, 1.1, size=(n, 1, 1)).astype(np.float32)
    x += rng.normal(0, 0.015, size=x.shape).astype(np.float32) * present

    for i in np.flatnonzero(rng.random(n) < 0.5):
        for f in rng.integers(1, t, size=rng.integers(1, 4)):
            x[i, f] = x[i, f - 1]
    return x


def lstm_model(num_of_classes, seq_len, features):
    model = Sequential()
    model.add(Input(shape=(seq_len, features)))
    model.add(LSTM(64, return_sequences=True))
    model.add(Dropout(0.3))
    model.add(LSTM(64))
    model.add(Dropout(0.3))
    model.add(Dense(64, activation="relu"))
    model.add(Dense(num_of_classes, activation="softmax"))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizers.Adam(learning_rate=0.001),
        metrics=["accuracy"],
    )
    callbacks = [
        ModelCheckpoint(MODEL_FILE, monitor="val_accuracy", verbose=1, save_best_only=True, mode="max"),
        EarlyStopping(monitor="val_accuracy", patience=12, mode="max"),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5),
    ]
    return model, callbacks


def train():
    train_x = np.array(load("train_sequences_mp"), dtype=np.float32)
    train_y = np.array(load("train_labels_mp"), dtype=np.int32)
    val_x = np.array(load("val_sequences_mp"), dtype=np.float32)
    val_y = np.array(load("val_labels_mp"), dtype=np.int32)
    test_x = np.array(load("test_sequences_mp"), dtype=np.float32)
    test_y = np.array(load("test_labels_mp"), dtype=np.int32)

    seq_len, raw_features = train_x.shape[1], train_x.shape[2]
    if raw_features != 128:
        raise SystemExit(f"Expected 128 raw features per frame, got {raw_features}.")
    print(f"{len(train_x)} train / {len(val_x)} val / {len(test_x)} test sequences, {seq_len} frames each")

    num_classes = int(max(train_y.max(), val_y.max(), test_y.max())) + 1
    print("Classes:", num_classes)

    rng = np.random.default_rng(0)
    aug = [augment(train_x, rng) for _ in range(AUG_COPIES)]
    train_x = expand_window(np.concatenate([train_x] + aug))      # 128 raw -> 180 per frame
    train_y = np.concatenate([train_y] * (1 + AUG_COPIES))
    val_x, test_x = expand_window(val_x), expand_window(test_x)
    features = train_x.shape[2]
    print("Training set after augmentation:", len(train_x), "- features per frame:", features)

    if os.path.exists(MODEL_FILE):
        backup = f"gesture_lstm_mp_backup_{time.strftime('%H%M%S')}.keras"
        shutil.copy(MODEL_FILE, backup)
        print("Backed up the current model to", backup)

    model, callbacks = lstm_model(num_classes, seq_len, features)
    model.summary()
    counts = np.bincount(train_y, minlength=num_classes)
    class_weight = {i: len(train_y) / (num_classes * max(int(c), 1)) for i, c in enumerate(counts)}

    model.fit(
        train_x, to_categorical(train_y, num_classes),
        validation_data=(val_x, to_categorical(val_y, num_classes)),
        epochs=60, batch_size=32, callbacks=callbacks, class_weight=class_weight,
    )
    best = load_model(MODEL_FILE)                 # the checkpoint with the best validation accuracy
    pred = best.predict(test_x, verbose=0).argmax(axis=1)
    print("\nTest accuracy (never used for training or selection): %.2f%%" % (100 * np.mean(pred == test_y)))
    wrong = pred != test_y
    for (t_, p_), k in Counter(zip(test_y[wrong].tolist(), pred[wrong].tolist())).most_common(8):
        print(f"  sign {t_} mistaken for {p_}: {k}x")


if __name__ == "__main__":
    train()
    K.clear_session()