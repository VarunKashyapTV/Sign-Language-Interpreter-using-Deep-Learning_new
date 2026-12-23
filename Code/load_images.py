import json
import os
import pickle
import sqlite3
from glob import glob

import numpy as np
from sklearn.utils import shuffle

SEQ_LEN, STRIDE = 30, 5
GAP = SEQ_LEN // STRIDE          # sequences closer than this still share frames (= 6)
DB_FILE = "gesture_db.db"
IDLE = "__idle__"
MIRROR_ONE_HAND = True           # add a left<->right mirrored copy of every one-hand sequence
MIRROR_TWO_HAND = False          # same for two-hand signs (turn on for left-handed versions of those too)
rng = np.random.default_rng(0)


def mirror(x):
    """Left<->right mirror of (N, T, 128) sequences: swap the hand slots, flip every x, flip dy."""
    h0, h1 = x[..., :63].copy(), x[..., 63:126].copy()
    h0[..., 0::3] *= -1
    h1[..., 0::3] *= -1
    m = x.copy()
    m[..., :63], m[..., 63:126] = h1, h0
    m[..., 127] *= -1
    return m


def is_one_hand(x):
    """True for sequences where (almost) no frame shows two hands."""
    s0 = np.abs(x[..., :63]).sum(-1) > 0
    s1 = np.abs(x[..., 63:126]).sum(-1) > 0
    return (s0 & s1).mean(axis=1) < 0.2


def make_idle(seqs, labels, n):
    """'No sign' examples: the start of one sign smoothly morphing into a different sign."""
    t = seqs.shape[1]
    out = []
    while len(out) < n:
        i, j = rng.integers(0, len(seqs), 2)
        if labels[i] == labels[j]:
            continue
        cut = rng.integers(t // 3, 2 * t // 3 + 1)
        w = np.clip((np.arange(t) - cut) / 8.0 + 0.5, 0, 1)[:, None]
        out.append(((1 - w) * seqs[i] + w * seqs[j]).astype(np.float32))
    return np.array(out)


def main():
    conn = sqlite3.connect(DB_FILE)
    db_names = {int(i): n for i, n in conn.execute("SELECT g_id, g_name FROM gesture")}
    conn.close()

    # --- every .npy file belongs to a class; files with the same sign name share one class ---
    entries = []
    for f in glob("gestures_mp/*.npy"):
        stem = os.path.splitext(os.path.basename(f))[0]
        if stem.isdigit():
            g_id = int(stem)
            name = db_names.get(g_id, f"sign_{g_id}")
        else:                                           # idle_live.npy is recorded from final.py (key I)
            g_id, name = 10 ** 9, IDLE if stem.startswith("idle") else stem
        if name.startswith("__idle"):
            name = IDLE
        entries.append((g_id, name, f))
    if not entries:
        raise FileNotFoundError("No .npy files found in gestures_mp/")
    entries.sort()

    classes = []
    for _, name, _ in entries:
        if name != IDLE and name not in classes:
            classes.append(name)
    classes.append(IDLE)                                # the idle class is always the last one
    idle_idx = len(classes) - 1
    n_signs = len(classes) - 1
    print("Classes:", classes)

    parts = {k: ([], []) for k in ("train", "test", "val")}
    for _, name, f in entries:
        idx = classes.index(name)
        seqs = np.load(f)                               # (N, SEQ_LEN, 128), kept in capture order
        n = len(seqs)
        a, b = int(0.70 * n), int(0.85 * n)
        pieces = {"train": seqs[:a], "test": seqs[a + GAP:b], "val": seqs[b + GAP:]}
        for k, p in pieces.items():
            if len(p):
                parts[k][0].append(p)
                parts[k][1].extend([idx] * len(p))
        print(f"  {name:10s} <- {os.path.basename(f)}: {n} sequences")

    for k in ("train", "test", "val"):
        seqs = np.concatenate(parts[k][0], axis=0)
        labels = np.array(parts[k][1])

        # 1) mirrored copies (left hand from right hand and the other way round)
        one = is_one_hand(seqs)
        pick = (labels == idle_idx) | (one & MIRROR_ONE_HAND) | (~one & MIRROR_TWO_HAND)
        seqs = np.concatenate([seqs, mirror(seqs[pick])])
        labels = np.concatenate([labels, labels[pick]])

        # 2) idle: cap real idle clips at two classes' worth, top up with synthetic ones if too few
        is_sign = labels != idle_idx
        avg = max(1, int(is_sign.sum() / n_signs))
        idle_pos = np.flatnonzero(~is_sign)
        if len(idle_pos) > 2 * avg:
            drop = rng.choice(idle_pos, len(idle_pos) - 2 * avg, replace=False)
            keep = np.ones(len(labels), bool)
            keep[drop] = False
            seqs, labels = seqs[keep], labels[keep]
            is_sign = labels != idle_idx
        n_synth = max(0, avg - int((~is_sign).sum()))
        if n_synth:
            seqs = np.concatenate([seqs, make_idle(seqs[is_sign], labels[is_sign], n_synth)])
            labels = np.concatenate([labels, np.full(n_synth, idle_idx)])

        seqs, labels = shuffle(seqs, labels, random_state=0)      # shuffle inside each split only
        print(f"{k}: {len(seqs)} sequences, {int((labels == idle_idx).sum())} of them idle")
        with open(f"{k}_sequences_mp", "wb") as fh:
            pickle.dump(seqs, fh)
        with open(f"{k}_labels_mp", "wb") as fh:
            pickle.dump(labels, fh)

    with open("classes_mp.json", "w", encoding="utf-8") as fh:
        json.dump(classes, fh)
    print(f"Wrote classes_mp.json ({len(classes)} classes)")


if __name__ == "__main__":
    main()