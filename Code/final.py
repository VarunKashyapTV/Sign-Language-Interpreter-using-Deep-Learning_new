import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import math
import queue
import sqlite3
import time
from collections import Counter, deque
from threading import Thread

import cv2
import numpy as np
import pyttsx3
import serial
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont
from serial.tools import list_ports
from tensorflow.keras.models import load_model

from hand_features import (SEQ_LEN, FEATURES, HAND_FEATURES, EXPANDED, build_features,
                           expand_window, extract_features, hand_shape)

BASE = os.path.dirname(os.path.abspath(__file__))     # works from any folder

# ---------- recognition settings ----------
PRED_STRIDE = 3          # predict every N frames once the buffer is full
CONF_THRESHOLD = 0.90    # top class must be at least this confident...
MARGIN = 0.40            # ...and beat the runner-up by at least this much (raise both to cut false positives)
VOTE_WINDOW = 6          # look at the last N predictions...
VOTE_NEEDED = 4          # ...and speak only if one sign wins at least this many (lower it if it feels slow)
HOLD_FRAMES = 4          # a hand missing for up to this many frames is filled in from its last position
HAND_GONE_FRAMES = 12    # after this many frames with no hand at all, the same word may be spoken again
IDLE_PREFIX = "__idle"   # any class whose name starts with this means "no sign"
IDLE_FILE = os.path.join(BASE, "gestures_mp", "idle_live.npy")   # clips recorded with the I key

# ---------- ESP32 link / tracking settings ----------
ESP_PORT = None          # e.g. "COM6". None = auto-detect (CP210x / CH340 USB-serial chips)
ESP_BAUD = 115200        # must match Serial.begin() in the sketch
SEND_INTERVAL = 0.066    # seconds between H/E messages (~15 per second)
EDGE_ZONE = 0.20         # hand last seen within 20 % of the left/right edge = "left via the edge"
SEEK_MAX_S = 2.0         # keep sweeping toward the edge for at most this long

model = load_model(os.path.join(BASE, "gesture_lstm_mp.keras"))
MODEL_FEATURES = int(model.input_shape[-1])
if int(model.input_shape[1]) != SEQ_LEN or MODEL_FEATURES not in (FEATURES, HAND_FEATURES, EXPANDED):
    raise SystemExit(
        f"The saved model expects input {tuple(model.input_shape[1:])} but the code produces "
        f"({SEQ_LEN}, {FEATURES}), ({SEQ_LEN}, {EXPANDED}) or ({SEQ_LEN}, {HAND_FEATURES}). Retrain."
    )
LEGACY_ONE_HAND = (MODEL_FEATURES == HAND_FEATURES)
USE_EXPAND = (MODEL_FEATURES == EXPANDED)
print(f"[model] {MODEL_FEATURES} features per frame"
      + (" (one-hand legacy mode)" if LEGACY_ONE_HAND else " (finger-geometry model)" if USE_EXPAND else ""))


@tf.function(input_signature=[tf.TensorSpec([1, SEQ_LEN, MODEL_FEATURES], tf.float32)])
def _infer(x):
    return model(x, training=False)


_infer(tf.zeros([1, SEQ_LEN, MODEL_FEATURES]))      # warm-up so the first real prediction is not slow


def load_names():
    path = os.path.join(BASE, "classes_mp.json")
    if os.path.exists(path):                          # written by load_images.py: class index -> name
        with open(path, encoding="utf-8") as f:
            names = dict(enumerate(json.load(f)))
        if len(names) != int(model.output_shape[-1]):
            raise SystemExit("classes_mp.json does not match the saved model. Run load_images.py, then retrain.")
        return names
    conn = sqlite3.connect(os.path.join(BASE, "gesture_db.db"))      # older models: class index = gesture id
    rows = conn.execute("SELECT g_id, g_name FROM gesture").fetchall()
    conn.close()
    return {int(i): n for i, n in rows}


NAMES = load_names()


def model_vec(found):
    """Raw per-frame vector: 128 numbers (two-hand layout), or 63 for the old one-hand model."""
    if not found:
        return None
    if not LEGACY_ONE_HAND:
        return build_features(found)
    pool = [pts for label, pts in found if label == "Right"] or [pts for _, pts in found]
    pts = max(pool, key=lambda p: p[0, 0])
    return hand_shape(pts)[0]


class HandHold:
    """Fills short detection gaps (overlapping hands, one bad frame) from the last known hands,
    so a sign window is not broken or turned into a one-hand pattern for a split second."""

    def __init__(self, hold=HOLD_FRAMES):
        self.hold = hold
        self.prev = []
        self.age = 0

    def update(self, found):
        if len(found) >= 2:
            self.prev, self.age = found[:2], 0
            return self.prev
        if self.prev and self.age < self.hold:
            if len(found) == 1 and len(self.prev) == 2:
                self.age += 1
                w = found[0][1][0, :2]
                gone = max(self.prev, key=lambda h: float(np.linalg.norm(h[1][0, :2] - w)))
                return [found[0], gone]                       # keep the hand that disappeared
            if len(found) == 0:
                self.age += 1
                return list(self.prev)
        self.prev, self.age = (found, 0) if found else ([], 0)
        return found


def save_idle(new_clips):
    """Appends clips recorded with the I key to gestures_mp/idle_live.npy; returns the new total."""
    if not new_clips:
        return 0
    data = np.array(new_clips, dtype=np.float32)
    if os.path.exists(IDLE_FILE):
        data = np.concatenate([np.load(IDLE_FILE), data])
    os.makedirs(os.path.dirname(IDLE_FILE), exist_ok=True)
    np.save(IDLE_FILE, data)
    return len(data)


# ====================== text-to-speech (separate Windows speech process) ======================
import re
import subprocess
from threading import Lock

is_voice_on = True
PS_SCRIPT = (
    "Add-Type -AssemblyName System.Speech;"
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
    "while (($line = [Console]::In.ReadLine()) -ne $null) {"
    " if ($line.Length -gt 0) { $s.SpeakAsyncCancelAll(); [void]$s.SpeakAsync($line) } }"
)


class Speaker:
    """Speaks through a background PowerShell process, so text-to-speech can never block or get
    stuck inside this program. The newest word always cuts off the previous one."""

    def __init__(self):
        self.proc = None
        self._start()

    def _start(self):
        try:
            self.proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", PS_SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                text=True, encoding="ascii", errors="ignore",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as e:
            self.proc = None
            print("[voice] Windows PowerShell speech not available:", e)

    def say(self, text):
        for _ in range(2):                          # the second try restarts the process if it died
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            if self.proc is None:
                return False
            try:
                self.proc.stdin.write(text + "\n")
                self.proc.stdin.flush()
                return True
            except (OSError, ValueError):
                self.proc = None
        return False


_fallback_lock = Lock()


def _fallback_say(text):
    if not _fallback_lock.acquire(blocking=False):
        return                                      # still speaking the previous word
    try:
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except ImportError:
            pass
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        print("[voice] fallback error:", e)
    finally:
        _fallback_lock.release()


speaker = Speaker()


def say_text(text):
    if not is_voice_on:
        return
    spoken = re.sub(r"[^A-Za-z0-9 ]+", " ", text).strip()      # "what/?" is spoken as "what"
    if not spoken:
        return
    print(f"[voice] {spoken}")
    if not speaker.say(spoken):
        Thread(target=_fallback_say, args=(spoken,), daemon=True).start()



        

# ====================== ESP32 serial link (non-blocking) ======================
class ESP32Link:
    """Sends text lines to the ESP32 from a background thread, so the camera loop never waits."""

    def __init__(self, port=None, baud=115200):
        self.ser = None
        self.q = queue.Queue(maxsize=50)
        self.thread = None
        port = port or self._find_port()
        if not port:
            print("[ESP32] not found - running WITHOUT servo/OLED.")
            return
        try:
            self.ser = serial.Serial(port, baud, timeout=0, write_timeout=0.2)
            time.sleep(2.0)                      # opening the port resets the ESP32; let it boot
            print(f"[ESP32] connected on {port}")
        except (serial.SerialException, OSError) as e:
            print(f"[ESP32] could not open {port}: {e}\n"
                  "        Close Arduino Serial Monitor / other programs using it. Running WITHOUT servo/OLED.")
            self.ser = None
            return
        self.thread = Thread(target=self._writer, daemon=True)
        self.thread.start()

    @staticmethod
    def _find_port():
        for p in list_ports.comports():
            desc = f"{p.description} {p.manufacturer or ''}".upper()
            if any(k in desc for k in ("CP210", "CH340", "CH910", "SILICON LABS", "USB SERIAL")):
                return p.device
        return None

    def _writer(self):
        while True:
            line = self.q.get()
            if line is None:
                break
            try:
                self.ser.write((line + "\n").encode("ascii", "ignore"))
            except (serial.SerialException, OSError):
                print("[ESP32] connection lost - continuing without it.")
                self.ser = None
                break

    def send(self, line):
        if self.ser is None:
            return
        try:
            self.q.put_nowait(line)
        except queue.Full:
            pass                                 # drop; a newer message will follow

    def close(self):
        if self.ser is None:
            return
        self.send("N")
        self.q.put(None)
        self.thread.join(timeout=1.0)
        try:
            self.ser.close()
        except Exception:
            pass


def clean(s, n):
    """ASCII only, no commas/newlines, last n characters (OLED + sketch line limits)."""
    s = str(s).encode("ascii", "ignore").decode().replace(",", " ").replace("\n", " ").strip()
    return s[-n:] if len(s) > n else s


def pick_target_x(found):
    """Horizontal centre (0..1) of the hand to follow. Right hand (user's view) has priority.
    The frame is already mirrored, so MediaPipe's 'Right' label = the user's right hand."""
    if not found:
        return None
    pool = [pts for label, pts in found if label == "Right"] or [pts for _, pts in found]
    pts = max(pool, key=lambda p: p[0, 0])      # if several, the one furthest right in the picture
    return float(np.clip(np.mean(pts[:, 0]), 0.0, 1.0))


def open_camera():
    cam = cv2.VideoCapture(1, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("External webcam (index 1) not found, falling back to camera index 0...")
        cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    return cam


# ====================== screen ======================
WINDOW = "Sign to Voice"
W, H = 1280, 720
UI_SCALE = 1.0           # 1.25 or 1.5 makes the whole window bigger on a high-resolution screen

BG, HEADER, CARD = (17, 24, 39), (31, 41, 68), (250, 246, 238)          # RGB (Pillow)
INK, LABEL, SOFT = (24, 24, 30), (92, 80, 68), (205, 214, 230)
WHITE, ORANGE, ORANGE_D = (255, 255, 255), (255, 122, 69), (196, 74, 18)
GREEN, RED, BLUE = (34, 160, 96), (214, 64, 69), (45, 110, 210)
AMBER, PURPLE, CHIP = (245, 166, 35), (140, 60, 170), (45, 58, 92)
TRACK, NOTE, NOTE_INK = (226, 218, 204), (255, 232, 130), (40, 30, 10)
NOTE_HEAD, MUTED_INK, OFF = (110, 85, 20), (120, 108, 96), (70, 84, 120)

FONT_DIR = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
_warned = False


def load_font(names, size):
    global _warned
    for n in names:
        for p in (n, os.path.join(FONT_DIR, n)):
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    if not _warned:
        print("[ui] no Windows fonts found - text will look plain. Check C:\\Windows\\Fonts.")
        _warned = True
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


SERIF_B = ["georgiab.ttf", "timesbd.ttf", "DejaVuSerif-Bold.ttf"]
SERIF_I = ["georgiai.ttf", "timesi.ttf", "DejaVuSerif-Italic.ttf"]
SANS = ["segoeui.ttf", "arial.ttf", "calibri.ttf", "DejaVuSans.ttf"]
SANS_B = ["segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"]
HAND = ["Inkfree.ttf", "segoepr.ttf", "comic.ttf", "segoeui.ttf"]

F_TITLE = load_font(SERIF_B, 44)
F_SUB = load_font(SANS, 22)
F_PILL = load_font(SANS_B, 22)
F_LABEL = load_font(SANS_B, 26)
F_SMALLB = load_font(SANS_B, 22)
F_PROMPT = load_font(SERIF_I, 56)
F_KEYS = load_font(SANS, 22)
F_KEYB = load_font(SANS_B, 22)
F_STEP = load_font(SANS_B, 32)
F_BADGE = load_font(SANS_B, 24)
F_HAND_H = load_font(HAND, 32)
F_HAND_L = load_font(HAND, 44)
WORD_FONTS = [load_font(SERIF_B, s) for s in (130, 110, 92, 76, 62, 50)]
BANNER_FONTS = [load_font(SANS_B, s) for s in (32, 28, 24, 20)]


def T(d, xy, text, font, fill, anchor="ls"):
    try:
        d.text(xy, text, font=font, fill=fill, anchor=anchor)
    except ValueError:                          # very old Pillow with the built-in bitmap font
        d.text(xy, text, font=font, fill=fill)


def fit(d, text, fonts, max_w):
    """The biggest font in the list for which the text still fits."""
    return next((f for f in fonts if d.textlength(text, font=f) <= max_w), fonts[-1])


def wrap(d, text, font, max_w):
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if d.textlength(trial, font=font) <= max_w:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = word
    if cur:
        lines.append(cur)
    return lines


def pill(d, right, text, fill):
    w = int(d.textlength(text, font=F_PILL)) + 32
    d.rounded_rectangle((right - w, 22, right, 62), 20, fill=fill)
    T(d, (right - w / 2, 42), text, F_PILL, WHITE, "mm")
    return right - w - 10


def draw_ui(cam_frame, s):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)

    # what is happening right now: colour, text colour, message
    if s["recording"]:
        col, fg, msg = PURPLE, WHITE, f"Recording 'nothing' ({s['clips']})  -  press I to stop"
    elif s["text"]:
        col, fg, msg = GREEN, WHITE, f"Got it!   {s['text']}"
    elif s["hands"] == 0:
        col, fg, msg = RED, WHITE, "Show your hand to the camera"
    elif not s["filled"]:
        col, fg, msg = BLUE, WHITE, "Watching...  keep signing"
    else:
        col, fg, msg = AMBER, INK, "Hold the sign steady"

    # ---- header ----
    d.rectangle((0, 0, W, 84), fill=HEADER)
    d.rectangle((0, 84, W, 88), fill=ORANGE)
    T(d, (28, 58), "Sign to Voice", F_TITLE, WHITE)
    sub_x = 28 + d.textlength("Sign to Voice", font=F_TITLE) + 24
    T(d, (sub_x, 58), "show a sign and I'll say it out loud", F_SUB, SOFT)
    x = W - 28
    for text_, fill in ((f"{s['fps']:.0f} fps", OFF),
                        ("Voice ON" if s["voice"] else "Voice OFF", GREEN if s["voice"] else OFF),
                        ("Servo OK" if s["esp_ok"] else "No servo", GREEN if s["esp_ok"] else OFF)):
        x = pill(d, x, text_, fill)

    # ---- camera, with a frame in the state colour ----
    d.rectangle((16, 100, 744, 648), outline=col, width=4)
    cam = cv2.cvtColor(cv2.resize(cam_frame, (720, 540)), cv2.COLOR_BGR2RGB)
    img.paste(Image.fromarray(cam), (20, 104))

    # first-use instructions, shown until the first word has been signed
    if s["hands"] == 0 and not s["word"] and not s["recording"]:
        ov = Image.new("RGBA", (680, 230), (0, 0, 0, 0))
        od = ImageDraw.Draw(ov)
        od.rounded_rectangle((0, 0, 679, 229), 18, fill=(10, 16, 30, 215))
        steps = ["Show your hand to the camera", "Make a sign and hold it steady", "I will say the word out loud"]
        for k, line in enumerate(steps):
            y = 56 + k * 62
            od.ellipse((26, y - 24, 62, y + 12), fill=ORANGE)
            T(od, (44, y - 6), str(k + 1), F_BADGE, INK, "mm")
            T(od, (82, y), line, F_STEP, WHITE)
        img.paste(ov, (40, 124), ov)

    # big banner across the bottom of the camera
    d.rectangle((20, 580, 740, 644), fill=col)
    T(d, (380, 612), msg, fit(d, msg, BANNER_FONTS, 690), fg, "mm")

    # ---- key buttons ----
    x = 20
    for key, label in (("V", "Voice"), ("C", "Clear"), ("I", "Record idle"), ("D", "Details"), ("Q", "Quit")):
        w = 60 + int(d.textlength(label, font=F_KEYS))
        d.rounded_rectangle((x, 658, x + w, 702), 12, fill=CHIP)
        d.rounded_rectangle((x + 8, 664, x + 38, 696), 8, fill=ORANGE)
        T(d, (x + 23, 680), key, F_KEYB, INK, "mm")
        T(d, (x + 48, 680), label, F_KEYS, WHITE, "lm")
        x += w + 10

    # ---- detected sign ----
    d.rounded_rectangle((760, 104, 1260, 324), 18, fill=CARD)
    d.rounded_rectangle((772, 120, 780, 308), 4, fill=col)
    T(d, (800, 148), "I see", F_LABEL, LABEL)
    if s["lock_n"] and not s["text"]:
        T(d, (1240, 148), f"locking in {s['lock_n']}/{VOTE_NEEDED}", F_SMALLB, ORANGE_D, "rs")
    elif s["details"] and s["guess"]:
        T(d, (1240, 148), f"guess: {s['guess']} {s['conf'] * 100:.0f}%", F_SMALLB, LABEL, "rs")
    if s["text"]:
        T(d, (800, 262), s["text"], fit(d, s["text"], WORD_FONTS, 440), INK)
    else:
        T(d, (800, 252), "Make a sign", F_PROMPT, MUTED_INK)
    d.rounded_rectangle((800, 288, 1240, 304), 8, fill=TRACK)
    prog = 1.0 if s["text"] else s["lock_n"] / VOTE_NEEDED
    if prog > 0:
        d.rounded_rectangle((800, 288, 800 + max(16, int(440 * prog)), 304), 8,
                            fill=GREEN if s["text"] else ORANGE)

    # ---- the sentence, on a handwritten note ----
    nw, nh = 488, 352
    note = Image.new("RGBA", (nw + 24, nh + 24), (0, 0, 0, 0))
    nd = ImageDraw.Draw(note)
    nd.rounded_rectangle((16, 16, nw + 10, nh + 10), 8, fill=(0, 0, 0, 60))       # soft shadow
    nd.rounded_rectangle((10, 10, nw, nh), 8, fill=NOTE)
    T(nd, (34, 56), "What you've signed:", F_HAND_H, NOTE_HEAD)
    sentence = s["word"].strip()
    sentence = sentence[:1].upper() + sentence[1:]
    lines = wrap(nd, sentence, F_HAND_L, nw - 62) if sentence else []
    if not lines:
        T(nd, (34, 120), "Words appear here as you sign", F_HAND_H, NOTE_HEAD)
    for k, line in enumerate(lines[-5:]):
        T(nd, (34, 116 + k * 54), line, F_HAND_L, NOTE_INK)
    note = note.rotate(1.0, resample=Image.BICUBIC, expand=True)
    img.paste(note, (752, 330), note)

    out = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    if UI_SCALE != 1.0:
        out = cv2.resize(out, None, fx=UI_SCALE, fy=UI_SCALE,
                         interpolation=cv2.INTER_AREA if UI_SCALE < 1 else cv2.INTER_CUBIC)
    return out
def text_mode(cam, esp):
    global is_voice_on
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    holder = HandHold()
    buffer = deque(maxlen=SEQ_LEN)
    votes = deque(maxlen=VOTE_WINDOW)
    text = ""
    word = ""
    frame_count = 0
    last_spoken = ""
    missing = 0
    reject_run = 0
    guess, conf, lock_n = "", 0.0, 0
    fps = 0.0
    t_prev = time.time()
    idle_rec, idle_new, show_details = False, [], True

    # tracking state
    last_x = None
    last_seen = 0.0
    last_tx = 0.0
    lost_sent = False
    # OLED state (only send when something changed)
    last_sent_sign = None
    last_sent_word = None

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        frame = cv2.resize(frame, (640, 480))
        frame, found = extract_features(frame)

        # ---------- servo tracking (uses the real detections only) ----------
        now = time.time()
        target_x = pick_target_x(found)
        if target_x is not None:
            last_x, last_seen, lost_sent = target_x, now, False
            if now - last_tx >= SEND_INTERVAL:
                esp.send(f"H,{int(target_x * 1000)}")
                last_tx = now
        else:
            near_edge = last_x is not None and (last_x < EDGE_ZONE or last_x > 1 - EDGE_ZONE)
            if near_edge and now - last_seen < SEEK_MAX_S:
                if now - last_tx >= SEND_INTERVAL:
                    esp.send("E,-1" if last_x < 0.5 else "E,1")    # sweep toward where it vanished
                    last_tx = now
            elif not lost_sent:
                esp.send("N")
                lost_sent = True

        # ---------- recognition (uses hands with short gaps filled in) ----------
        vec = model_vec(holder.update(found))
        if vec is not None:
            buffer.append(vec)
            missing = 0
        else:
            buffer.clear()
            votes.clear()
            missing += 1
            guess, conf, lock_n = "", 0.0, 0
            if missing > HAND_GONE_FRAMES:
                last_spoken = ""
                text = ""

        frame_count += 1
        if idle_rec and len(buffer) == SEQ_LEN and frame_count % 6 == 0:
            idle_new.append(np.array(buffer, dtype=np.float32))        # a clip of "nothing"

        if len(buffer) == SEQ_LEN and frame_count % PRED_STRIDE == 0:
            seq = np.asarray(buffer, dtype=np.float32)[None]          # (1, SEQ_LEN, raw features)
            if USE_EXPAND:
                seq = expand_window(seq)                              # same transform as in training
            probs = _infer(tf.constant(seq)).numpy()[0]
            order = np.argsort(probs)
            c1, c2 = int(order[-1]), int(order[-2])
            conf, margin = float(probs[c1]), float(probs[c1] - probs[c2])
            name = NAMES.get(c1, "")
            is_sign = bool(name) and not name.startswith(IDLE_PREFIX)
            guess = name if is_sign else ""
            ok = is_sign and conf >= CONF_THRESHOLD and margin >= MARGIN
            votes.append(c1 if ok else -1)

            good = [v for v in votes if v >= 0]
            top, n = Counter(good).most_common(1)[0] if good else (-1, 0)
            lock_n = min(n, VOTE_NEEDED)
            if n >= VOTE_NEEDED:
                predicted = NAMES[top]
                reject_run = 0
                if predicted != last_spoken and not idle_rec:
                    say_text(predicted)
                    word += predicted + " "
                    last_spoken = predicted
                text = predicted
            else:
                text = ""
                reject_run += 1
                if reject_run >= 6:               # about 0.6 s without a confident sign: same word may repeat
                    last_spoken = ""

        # ---------- OLED updates ----------
        if text != last_sent_sign:
            esp.send("S," + clean(text, 10))
            last_sent_sign = text
        if word != last_sent_word:
            esp.send("W," + clean(word, 63))
            last_sent_word = word

        # ---------- screen ----------
        t_now = time.time()
        fps = 0.9 * fps + 0.1 / max(t_now - t_prev, 1e-6)
        t_prev = t_now
        cv2.imshow(WINDOW, draw_ui(frame, {
            "hands": len(found), "text": text, "guess": guess, "conf": conf, "lock_n": lock_n,
            "filled": len(buffer) == SEQ_LEN, "word": word, "voice": is_voice_on, "fps": fps,
            "esp_ok": esp.ser is not None, "recording": idle_rec, "clips": len(idle_new),
            "details": show_details,
        }))

        keypress = cv2.waitKey(1)
        if keypress == ord("q"):
            break
        elif keypress == ord("v"):
            is_voice_on = not is_voice_on
        elif keypress == ord("d"):
            show_details = not show_details
        elif keypress == ord("c"):              # clear the sentence
            word = ""
            esp.send("C")
            last_sent_sign, last_sent_word = "", ""
        elif keypress == ord("i"):              # start / stop recording "nothing" clips
            if LEGACY_ONE_HAND:
                print("[idle] recording needs the 128-feature model.")
            elif idle_rec:
                idle_rec = False
                print(f"[idle] saved - {save_idle(idle_new)} clips in total")
                idle_new = []
            else:
                idle_rec = True

    if idle_new:
        print(f"[idle] saved - {save_idle(idle_new)} clips in total")
    return 0


def recognize():
    esp = ESP32Link(ESP_PORT, ESP_BAUD)
    cam = open_camera()
    try:
        text_mode(cam, esp)
    finally:
        esp.close()
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    recognize()