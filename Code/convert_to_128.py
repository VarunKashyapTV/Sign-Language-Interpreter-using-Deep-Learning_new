import glob
import os
import shutil

import numpy as np

SRC = "gestures_mp"
BACKUP = "gestures_mp_backup"
HF = 63
SLOT = 1    # 1 = right-hand slot (what the live code uses for a right hand). Use 0 only if the old signs were done with the LEFT hand.

if not os.path.exists(BACKUP):
    shutil.copytree(SRC, BACKUP)
    print("Backup saved to", BACKUP)

for f in sorted(glob.glob(os.path.join(SRC, "*.npy"))):
    a = np.load(f)
    if a.shape[-1] == 63:
        out = np.zeros((a.shape[0], a.shape[1], 128), np.float32)
        out[:, :, SLOT * HF:(SLOT + 1) * HF] = a
        np.save(f, out)
        print(f"{f}: converted 63 -> 128 (slot {SLOT})")
    else:
        s0 = float(np.abs(a[:, :, :HF]).mean())
        s1 = float(np.abs(a[:, :, HF:2 * HF]).mean())
        print(f"{f}: already 128 | slot0 use {s0:.3f}, slot1 use {s1:.3f}")