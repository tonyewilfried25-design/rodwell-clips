import hashlib
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

try:
    from scenedetect import ContentDetector, SceneManager, open_video
except ImportError:  # pragma: no cover
    ContentDetector = None
    SceneManager = None
    open_video = None


DATA = Path("data")
DATA.mkdir(exist_ok=True)

TMP_JOBS_DIR = Path(os.environ.get("RODWELL_TMP_DIR", "/tmp/rodwell_jobs"))
TMP_JOBS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Rodwell Clips")
JOBS: dict = {}
_WHISPER_CACHE: dict = {}
_WHISPER_LOCK = threading.Lock()
_PROC_LOCK = threading.Lock()
_ACTIVE_PROCS: dict[str, set[subprocess.Popen]] = {}

ASPECT_RATIOS = {
    "9:16": (9, 16, 1080, 1920),
    "1:1": (1, 1, 1080, 1080),
    "16:9": (16, 9, 1920, 1080),
    "4:5": (4, 5, 1080, 1350),
    "2:3": (2, 3, 1080, 1620),
    "3:4": (3, 4, 1080, 1440),
}

RES_LONG_EDGE = {
    "720p": 1280,
    "1080p": 1920,
    "2160p": 3840,
}

CLIP_FILTERS = {
    # contrast, brightness, saturation, then red, green and blue shift in the shadows; all at strength 50
    "none": None,
    "warm_hook": (1.06, 0.015, 1.14, 0.05, 0.015, -0.04),
    "cinematic": (1.10, -0.015, 0.94, 0.025, 0.0, 0.04),
    "vivid": (1.08, 0.015, 1.22, 0, 0, 0),
    "bw": (1.12, 0.01, 0.0, 0, 0, 0),
    "contrast": (1.14, 0.0, 1.04, 0, 0, 0),
}


def clean_filter(name: str | None, strength=50) -> str:
    """A filter is stored as "vivid@70": its name and its strength from 0 to 100."""
    name, _, own = str(name or "none").partition("@")
    if name not in CLIP_FILTERS or name == "none":
        return "none"
    try:
        value = float(own or strength)
    except (TypeError, ValueError):
        value = 50.0
    return f"{name}@{max(0, min(100, round(value)))}"


def filter_chain(spec: str | None) -> str:
    """FFmpeg filters for a stored filter. The preview uses exactly the same text."""
    name, _, strength = clean_filter(spec).partition("@")
    if name == "none" or strength == "0":
        return ""
    c, b, s, r, g, bl = CLIP_FILTERS[name]
    k = float(strength) / 50
    k = k if k <= 1 else 1 + (k - 1) * 1.5
    mix = f"eq=contrast={1 + (c - 1) * k:.3f}:brightness={b * k:.3f}:saturation={max(0.0, 1 + (s - 1) * min(k, 1 if name == 'bw' else k)):.3f}"
    if r or g or bl:
        mix += f",colorbalance=rs={r * k:.3f}:gs={g * k:.3f}:bs={bl * k:.3f}"
    return mix


HOOK_STYLE_GUIDES = {
    # Every example names its subject. Vague examples make the AI write vague hooks.
    "auto": "Tone: natural, curious, like telling a friend. Examples: 'Can we make it rain on wildfires?', 'Your phone knows when you are sick', 'Why pilots fear clear skies'.",
    "podcast": "Tone: sharp and curious about the business side. Examples: 'Airlines lose millions to one storm', 'Why burgers got so expensive', 'The rent mistake that kills restaurants'.",
    "gaming": "Tone: energetic gaming reaction. Examples: 'He beat the boss with one arrow', 'This grenade ended the match', 'Can you win without shooting?'.",
    "story": "Tone: emotional storytelling. Examples: 'He sold his house for this dog', 'The letter that ended their marriage', 'She missed the plane that crashed'.",
}

HEX_COLOR_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _clean_hex(val: str | None, fallback: str) -> str:
    s = (val or "").strip()
    if HEX_COLOR_RE.match(s):
        return s.lstrip("#").upper()
    return fallback.lstrip("#").upper()


def _hex_to_ass_bgr(hex_rgb: str, alpha: float = 1.0) -> str:
    c = _clean_hex(hex_rgb, "FFFFFF")
    r, g, b = c[0:2], c[2:4], c[4:6]
    a_val = max(0, min(255, int(round((1.0 - max(0.0, min(1.0, alpha))) * 255))))
    return f"&H{a_val:02X}{b}{g}{r}"


def _hex_to_ff_color(hex_rgb: str, alpha: float = 1.0) -> str:
    c = _clean_hex(hex_rgb, "FFFFFF")
    a = max(0.0, min(1.0, float(alpha)))
    if a >= 0.999:
        return f"0x{c}"
    return f"0x{c}@{a:.2f}"


class ClipEdit(BaseModel):
    keep: list[int]
    text: dict[int, str] = {}


class RerenderRequest(BaseModel):
    top_text: str = ""
    top_x_pct: float | None = None
    top_y_pct: float | None = None
    top_text_scale_pct: float | None = None
    caption_x_pct: float | None = None
    caption_y_pct: float | None = None
    caption_scale_pct: float | None = None
    logo_x_pct: float | None = None
    logo_y_pct: float | None = None
    logo_scale_pct: float | None = None
    clip_filter: str | None = None
    filter_strength: float = 50
    opening: str | None = None
    fit_mode: str | None = None
    backdrop: str | None = None
    all_versions: bool = False
    captions: bool | None = None
    caption_color: str | None = None
    caption_highlight_color: str | None = None
    caption_bg_enabled: bool | None = None
    caption_bg_color: str | None = None
    caption_bg_opacity: float | None = None
    top_text_color: str | None = None
    top_bg_enabled: bool | None = None
    top_bg_color: str | None = None
    top_bg_opacity: float | None = None
    paced_emphasis: bool | None = None
    smart_framing: bool | None = None
    clean_motion: bool | None = None
    premium_encode: bool | None = None
    audio_polish: bool | None = None
    trim_opening_silence: bool | None = None
    loop_cut: bool | None = None
    split_top_x: float | None = None
    split_bottom_x: float | None = None
    hide_mode: str | None = None
    hide_x_pct: float | None = None
    hide_y_pct: float | None = None
    hide_w_pct: float | None = None
    hide_h_pct: float | None = None
    variant_url: str | None = None
    edit: ClipEdit | None = None


class JobCancelledError(Exception):
    pass


def log(msg: str):
    print(msg, flush=True)


def _safe_delete_file(path: Path) -> None:
    try:
        if path.exists() and path.is_file():
            path.unlink()
            log(f"[CLEANUP] Deleted file: {path.name}")
    except OSError as exc:
        log(f"[CLEANUP] Could not delete {path}: {exc}")


def pick_video_encoder_args(premium_encode: bool = True) -> list[str]:
    if premium_encode:
        return ["-c:v", "libx264", "-preset", "medium", "-crf", "16"]
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "21"]


def build_audio_polish_filter(enabled: bool = True, loop_cut: bool = False, clip_dur: float = 0.0, gain: float = 0.0) -> str:
    parts: list[str] = []
    if enabled:
        parts.append("highpass=f=80,afftdn=nf=-25,deesser=i=0.2,loudnorm=I=-14:TP=-1.5:LRA=11")
    if gain:
        parts.append(f"volume={gain:.1f}dB,alimiter=limit=0.84:level=false")
    if loop_cut and clip_dur >= 1.0:
        # Only long enough to avoid a click where the loop restarts
        fade_d = 0.02
        out_st = max(0.0, float(clip_dur) - fade_d)
        parts.append(f"afade=t=in:st=0:d={fade_d:.2f},afade=t=out:st={out_st:.3f}:d={fade_d:.2f}")
    return ",".join(parts)


FILLERS = {"um", "uh", "uhm", "erm", "hmm", "mm", "euh"}
MAX_PAD = 0.25


def _tok(w) -> str:
    return re.sub(r"[^\w']", "", str(w.get("w", "")).lower())


def _span(start_t, end_t, words):
    return [k for k, w in enumerate(words or []) if float(w["e"]) > start_t and float(w["s"]) < end_t]


def _lead_in(words, k) -> float:
    """Start just before word k without catching the previous word."""
    prev_end = float(words[k - 1]["e"]) if k else 0.0
    s = float(words[k]["s"])
    return round(max(0.0, min(s, max(s - 0.08, prev_end))), 3)


def _tail_out(words, k, limit) -> float:
    """Let word k ring out, but stop before the next word."""
    e = float(words[k]["e"])
    nxt = float(words[k + 1]["s"]) if k + 1 < len(words) else limit
    return round(min(limit, max(e, min(e + MAX_PAD, nxt - 0.02))), 3)


def trim_opening_silence(start_t: float, end_t: float, words, enabled: bool = True) -> float:
    idx = _span(start_t, end_t, words) if enabled else []
    while len(idx) > 1 and _tok(words[idx[0]]) in FILLERS:
        idx.pop(0)
    if not idx:
        return float(start_t)
    s = _lead_in(words, idx[0])
    return s if s > start_t and end_t - s >= 3.0 else float(start_t)


def trim_trailing_silence(start_t: float, end_t: float, words, enabled: bool = False) -> float:
    idx = _span(start_t, end_t, words) if enabled else []
    if not idx:
        return float(end_t)
    e = _tail_out(words, idx[-1], float(end_t))
    return e if e - start_t >= 3.0 else float(end_t)


def _snap_to_word_boundaries(start_t: float, end_t: float, words, duration: float) -> tuple[float, float]:
    """Cut like an editor: prefer sentence or pause boundaries, never mid-word."""
    s = max(0.0, min(float(start_t), max(0.0, duration - 1.0)))
    e = max(s + 1.0, min(float(end_t), duration))
    if not words:
        return round(s, 3), round(e, 3)
    n = len(words)

    def ends(k):
        return k == n - 1 or str(words[k]["w"]).rstrip('"').endswith((".", "!", "?")) or float(words[k + 1]["s"]) - float(words[k]["e"]) > 0.5

    def nearest(t, key, good, window):
        window = min(window, max(1.5, (e - s) * 0.25))
        near = [k for k in range(n) if good(k) and abs(float(words[k][key]) - t) <= window]
        if not near:
            near = range(n)
        return min(near, key=lambda k: abs(float(words[k][key]) - t))

    i = nearest(s, "s", lambda k: k == 0 or ends(k - 1), 4.0)
    j = nearest(e, "e", ends, 5.0)
    if j <= i:
        j = nearest(s + max(3.0, e - s), "e", ends, 8.0)
    while i < j and _tok(words[i]) in FILLERS:
        i += 1
    s2 = _lead_in(words, i)
    e2 = _tail_out(words, j, duration)
    if e2 <= s2 + 1.5:
        e2 = min(duration, s2 + 3.0)
    return s2, e2

def detect_scene_cuts(src: Path, start_t: float, end_t: float, job: str | None = None) -> list[tuple[float, float]]:
    a = max(0.0, float(start_t))
    b = max(a + 0.5, float(end_t))
    dur = b - a
    if dur < 1.5 or open_video is None or SceneManager is None or ContentDetector is None:
        return [(a, b)]

    check_cancelled(job)
    video = None
    try:
        video = open_video(str(src.resolve()))
        sm = SceneManager()
        sm.add_detector(ContentDetector(threshold=27.0))
        video.seek(a)
        sm.detect_scenes(video=video, end_time=b, show_progress=False)
        scene_list = sm.get_scene_list()
        if not scene_list:
            return [(a, b)]

        # Contiguous shots from a to b; anything under 0.5s joins its neighbour
        cuts = [a]
        for s_tc, _ in scene_list[1:]:
            t = float(s_tc.seconds)
            if t - cuts[-1] >= 0.5 and b - t >= 0.5:
                cuts.append(round(t, 3))
        segments = list(zip(cuts, [*cuts[1:], b]))
        return segments
    except JobCancelledError:
        raise
    except Exception as exc:
        log(f"[SCENEDETECT] Fallback to single segment: {exc}")
        return [(a, b)]
    finally:
        if video is not None:
            try:
                video.release()
            except Exception:
                pass


# ---------------------------------------------------------------- body tracking
MODELS = Path(__file__).resolve().parent / "models"
_BODY_NETS: dict | None = None
_BODY_LOCK = threading.Lock()
_FACE_NET = None
_FACE_LOCK = threading.Lock()
MASK_W, MASK_H = 160, 90


def body_nets() -> dict:
    """Person outline models (MediaPipe Selfie Segmentation, Apache-2.0)."""
    global _BODY_NETS
    if _BODY_NETS is None:
        _BODY_NETS = {}
        if cv2 is None or np is None:
            log("[TRACKING] OpenCV is not available; body tracking is off.")
        else:
            try:
                _BODY_NETS = {
                    "wide": cv2.dnn.readNetFromTFLite(str(MODELS / "selfie_segmentation_landscape.tflite")),
                    "square": cv2.dnn.readNetFromTFLite(str(MODELS / "selfie_segmentation.tflite")),
                }
            except Exception as exc:
                log(f"[TRACKING] Body model could not be loaded; body tracking is off: {exc}")
    return _BODY_NETS


def face_net():
    """Face finder (YuNet, MIT licence). It only guards the head and spots who is talking; the crop still follows the body."""
    global _FACE_NET
    if _FACE_NET is None:
        try:
            _FACE_NET = cv2.FaceDetectorYN.create(str(MODELS / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.6, 0.3, 50)
        except Exception as exc:
            log(f"[TRACKING] Face model could not be loaded; heads are estimated from the body outline: {exc}")
            _FACE_NET = False
    return _FACE_NET


def find_faces(frame) -> list[dict]:
    """Faces in one BGR frame, in pixels: box, score and mouth area."""
    net = face_net()
    if not net:
        return []
    h, w = frame.shape[:2]
    with _FACE_LOCK:
        net.setInputSize((w, h))
        _, rows = net.detect(frame)
    out = []
    for r in rows if rows is not None else []:
        x, y, fw, fh = (float(v) for v in r[:4])
        if fw >= 7 and fh >= 7:
            mx, my = float(r[10] + r[12]) / 2, float(r[11] + r[13]) / 2
            out.append({"x": x, "y": y, "w": fw, "h": fh, "score": float(r[14]), "mouth": (mx, my), "eyes_mid": float(r[4] + r[6]) / 2, "eyes": float(r[5] + r[7]) / 2})
    return out


def find_people(frame) -> list[dict]:
    """People in one BGR frame. All positions are 0..1; hx, hy, hw describe the head, bx the whole body."""
    nets = body_nets()
    if not nets:
        return []
    h, w = frame.shape[:2]
    mask = np.zeros((MASK_H, MASK_W), np.float32)

    def scan(net, x0, x1, size):
        net.setInput(cv2.dnn.blobFromImage(frame[:, x0:x1], 1 / 255.0, size, swapRB=True))
        part = net.forward()[0, 0]
        a, b = round(x0 / w * MASK_W), round(x1 / w * MASK_W)
        mask[:, a:b] = np.maximum(mask[:, a:b], cv2.resize(part, (b - a, MASK_H)))

    with _BODY_LOCK:
        if w > h * 1.2:
            scan(nets["wide"], 0, w, (256, 144))
            # Overlapping square sections find people the full view misses
            for i in range(3):
                x = round(i * (w - h) / 2)
                scan(nets["square"], x, x + h, (256, 256))
        else:
            scan(nets["square"], 0, w, (256, 256))
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0.5).astype(np.uint8))
    faces = find_faces(frame)
    people, used = [], set()
    for k in range(1, n):
        x0, y0, bw, bh, area = (int(v) for v in stats[k])
        if area < 0.004 * MASK_W * MASK_H:
            continue
        blob = labels[y0:y0 + bh, x0:x0 + bw] == k
        cols = blob.sum(axis=0)
        inside = []
        for j, f in enumerate(faces):
            fx, fy = (f["x"] + f["w"] / 2) / w, (f["y"] + f["h"] / 2) / h
            if x0 <= fx * MASK_W <= x0 + bw and y0 - 3 <= fy * MASK_H <= y0 + bh and j not in used:
                inside.append(j)
        base = {"area": area / (MASK_W * MASK_H), "sure": float(mask[y0:y0 + bh, x0:x0 + bw][blob].mean())}
        used.update(inside)
        for j in inside:
            f = faces[j]
            fx = (f["x"] + f["w"] / 2) / w
            # People who overlap share one outline: give each face its own part of it
            lo = max([x0, *(MASK_W * ((faces[o]["x"] + faces[o]["w"] / 2) / w + fx) / 2 for o in inside if faces[o]["x"] < f["x"])])
            hi = min([x0 + bw, *(MASK_W * ((faces[o]["x"] + faces[o]["w"] / 2) / w + fx) / 2 for o in inside if faces[o]["x"] > f["x"])])
            part = cols[int(lo) - x0:max(int(lo) - x0 + 1, math.ceil(hi) - x0)]
            bx = (int(lo) + float((part * np.arange(len(part))).sum() / max(1, part.sum()))) / MASK_W
            people.append({**base, "area": base["area"] * float(part.sum()) / max(1, cols.sum()), "bx": bx, "hx": fx,
                           "hy": (f["y"] + f["h"] / 2) / h, "hw": f["w"] / w, "hh": f["h"] / h, "face": f})
        if not inside:
            # No face visible (turned away, too small): the head is the top of the outline
            top = blob[:max(2, round(bh * 0.2))]
            c = top.sum(axis=0)
            wide = float(np.median(top.sum(axis=1)))
            people.append({**base, "bx": (x0 + float((cols * np.arange(bw)).sum() / cols.sum())) / MASK_W,
                           "hx": (x0 + float((c * np.arange(bw)).sum() / max(1, c.sum()))) / MASK_W,
                           "hy": (y0 + bh * 0.1) / MASK_H, "hw": min(0.35, wide / MASK_W), "hh": bh * 0.2 / MASK_H, "face": None})
    for j, f in enumerate(faces):
        if j not in used and f["score"] >= 0.75:
            people.append({"area": 6 * f["w"] * f["h"] / (w * h), "sure": f["score"], "bx": (f["x"] + f["w"] / 2) / w, "hx": (f["x"] + f["w"] / 2) / w,
                           "hy": (f["y"] + f["h"] / 2) / h, "hw": f["w"] / w, "hh": f["h"] / h, "face": f})
    return sorted(people, key=lambda o: -o["area"])


def _median(vals):
    vals = sorted(vals)
    return float(vals[len(vals) // 2])


def _distance(points: list[dict], p: dict, t: float) -> float:
    """How far a person is from where this track should be by now; up to 1 counts as the same person."""
    last, gap = points[-1], t - points[-1]["t"]
    x = last["hx"]
    if len(points) > 1 and last["t"] > points[-2]["t"]:
        x += max(-0.8, min(0.8, (last["hx"] - points[-2]["hx"]) / (last["t"] - points[-2]["t"]))) * min(gap, 0.4)
    reach = 0.07 + 0.8 * min(0.2, max(p["hw"], last["hw"])) + 0.04 * min(2.0, gap)
    return min(abs(x - p["hx"]), abs(last["hx"] - p["hx"])) / reach + 0.3 * abs(last["hy"] - p["hy"]) / reach


def watch_people(src: Path, start: float, end: float, src_w: int, src_h: int, job: str | None = None) -> dict:
    """Everybody in one camera shot, sampled about five times a second."""
    dur = max(0.3, end - start)
    fps = min(5.0, 150 / dur)
    gw = 640
    gh = max(64, round(src_h * gw / max(1, src_w) / 2) * 2)
    if gh > 640:
        gw, gh = max(64, round(gw * 640 / gh / 2) * 2), 640
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-t", f"{dur:.3f}", "-i", str(src.resolve()),
           "-vf", f"fps={fps:.3f},scale={gw}:{gh}", "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    register_proc(job, proc)
    tracks: list[dict] = []
    motion, prev, n = [], None, 0
    try:
        while n < 160:
            check_cancelled(job)
            buf = proc.stdout.read(gw * gh * 3)
            if len(buf) < gw * gh * 3:
                break
            img = np.frombuffer(buf, np.uint8).reshape(gh, gw, 3)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            diff = cv2.absdiff(gray, prev) if prev is not None else None
            if diff is not None:
                motion.append(diff.mean(axis=0))
            prev = gray
            t, used = n / fps, set()
            for p in find_people(img)[:8]:
                p["t"], p["move"], p["talk"] = t, 0.0, 0.0
                if diff is not None:
                    hw = max(p["hw"], 0.02)
                    x0, x1 = int(max(0, (min(p["bx"], p["hx"]) - hw * 1.2) * gw)), int(min(1, max(p["bx"], p["hx"]) + hw * 1.2) * gw)
                    y0 = int(max(0, p["hy"] - p["hh"]) * gh)
                    zone = diff[y0:min(gh, y0 + max(8, int(p["hh"] * 5 * gh))), x0:max(x0 + 2, x1)]
                    p["move"] = float((zone > 14).mean()) if zone.size else 0.0
                    f = p.pop("face", None)
                    if f and f["w"] >= 22:
                        # Lips move more than the eyes and forehead when somebody talks
                        r, (mx, my) = f["w"] * 0.28, f["mouth"]
                        lips = diff[int(max(0, my - r * 0.7)):int(my + r), int(max(0, mx - r)):int(mx + r)]
                        brow = diff[int(max(0, f["y"])):int(max(2, f["y"] + f["h"] * 0.3)), int(max(0, mx - r)):int(mx + r)]
                        if lips.size and brow.size:
                            p["talk"] = max(0.0, float(lips.mean()) - 1.3 * float(brow.mean()))
                p["seen"] = p.pop("face", None) is not None or p["talk"] > 0
                best = min(((_distance(tr["p"], p, t), k) for k, tr in enumerate(tracks)
                            if k not in used and t - tr["p"][-1]["t"] <= 2.0), default=(9, -1))
                if best[0] <= 1.0:
                    tracks[best[1]]["p"].append(p)
                    used.add(best[1])
                else:
                    tracks.append({"p": [p]})
                    used.add(len(tracks) - 1)
            n += 1
        proc.stdout.close()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        unregister_proc(job, proc)
    x = 0.5
    if motion:
        energy = np.mean(motion, axis=0)
        energy = np.clip(energy - np.median(energy), 0, None)
        if energy.sum() > 1.0:
            x = float((energy * np.linspace(0, 1, gw)).sum() / energy.sum())
    return {"fps": fps, "n": n, "dur": dur, "tracks": [tr["p"] for tr in tracks], "action": x}


def _real_person(points: list[dict], n: int) -> bool:
    """Coats, posters and furniture never move and never show a face."""
    if len(points) < max(2, 0.03 * n):
        return False
    share = lambda test: sum(1 for p in points if test(p)) / len(points)
    if share(lambda p: p["seen"]) >= 0.1:
        return True
    sure = sum(p["sure"] for p in points) / len(points)
    return sure >= 0.7 and share(lambda p: p["move"] >= 0.03) >= 0.1


def _drop_leftovers(points: list[dict]) -> list[dict]:
    """After somebody walks out, a window or chair can keep the track alive: remove such small, still, faceless stretches."""
    alive = [p["area"] for p in points if p["move"] >= 0.03 or p["seen"]]
    if not alive:
        return points
    usual = _median(alive)
    out = []
    for p in points:
        near = [q for q in points if abs(q["t"] - p["t"]) <= 1.0]
        faceless = not any(q["seen"] for q in near)
        gone = faceless and all(q["move"] < 0.05 for q in near) and p["area"] < 0.6 * usual
        lifeless = faceless and all(q["move"] < 0.004 for q in near) and p["area"] < 0.08
        if not (gone or lifeless):
            out.append(p)
    return out


def _with_neighbours(people: list, main: int, value, pts: list[dict], reach: float) -> list[dict]:
    """Two or three people who fit in the crop together are framed together."""
    if not pts:
        return pts
    group = {round(p["t"], 3): [p] for p in pts}
    for k, tr in enumerate(people):
        if k == main or float(value[k].mean()) < 0.4 * float(value[main].mean()) * len(tr) / max(1, len(people[main])):
            continue
        near = {round(p["t"], 3): p for p in tr}
        both = [t for t in group if t in near]
        if len(both) < 0.7 * len(group):
            continue
        trial = {t: [*ps, *([near[t]] if t in near else [])] for t, ps in group.items()}
        width = [max(p["hx"] + p["hw"] / 2 for p in trial[t]) - min(p["hx"] - p["hw"] / 2 for p in trial[t]) for t in both]
        if max(width) <= 0.86 * reach and _median([near[t]["area"] for t in both]) >= 0.35 * _median([p["area"] for p in pts]):
            group = trial
    out = []
    for p in pts:
        ps = group[round(p["t"], 3)]
        lo, hi = min(q["hx"] - q["hw"] / 2 for q in ps), max(q["hx"] + q["hw"] / 2 for q in ps)
        out.append(p if len(ps) == 1 else {**p, "hx": (lo + hi) / 2, "bx": (lo + hi) / 2, "hw": hi - lo})
    return out


def pick_subject(data: dict, reach: float) -> tuple[list[dict], tuple | None, bool]:
    """Who to follow and when.

    Returns the stretches [{"t0", "t1", "points" or None}], the two main people when there are two, and whether
    they are both equally important. "points" is None where nobody can be followed with confidence.
    """
    n, dur = max(1, data["n"]), data["dur"]
    people = [tr for tr in map(_drop_leftovers, data["tracks"]) if _real_person(tr, n)]
    nothing = [{"t0": 0.0, "t1": dur, "points": None}]
    if not people:
        return nothing, None, False
    biggest = max(_median([p["area"] for p in tr]) for tr in people)
    step = 0.5
    slots = max(1, math.ceil(dur / step))

    def worth(p):
        return math.sqrt(p["area"] / biggest) * (1 + 1.6 * min(1.0, p["move"] / 0.2) + 1.8 * min(1.0, p["talk"] / 4.0))

    value = np.zeros((len(people), slots))
    for k, tr in enumerate(people):
        count = np.zeros(slots)
        for p in tr:
            q = min(slots - 1, int(p["t"] / step))
            value[k, q] += worth(p)
            count[q] += 1
        value[k] /= np.maximum(1, count)
        # Judge people over about two seconds, not on one gesture
        value[k] = np.convolve(np.pad(value[k], 2, mode="edge"), np.ones(5) / 5, "valid")
    value /= max(1e-6, float(np.median(value.max(axis=0))))

    # Stay with one person unless somebody else clearly matters more for a while
    cost, back = value[:, 0].copy(), []
    for q in range(1, slots):
        jump = float(cost.max()) - 2.4
        came = np.where(cost >= jump, np.arange(len(people)), int(cost.argmax()))
        back.append(came)
        cost = np.maximum(cost, jump) + value[:, q]
    who = [int(cost.argmax())]
    for came in reversed(back):
        who.append(int(came[who[-1]]))
    who.reverse()

    main = max(set(who), key=who.count)
    mid = lambda tr, key: _median([p[key] for p in tr])
    times = {round(p["t"], 3) for p in people[main]}
    pair, equal = None, False
    for k in sorted(range(len(people)), key=lambda k: -float(value[k].mean())):
        tr = people[k]
        both = len(times & {round(p["t"], 3) for p in tr})
        if k != main and both >= 0.3 * n and mid(tr, "area") >= 0.2 * mid(people[main], "area") and abs(mid(tr, "hx") - mid(people[main], "hx")) >= 0.2:
            pair = tuple(sorted((mid(people[main], "hx"), mid(tr, "hx"))))
            calm = max(value[k].max() - value[k].min(), value[main].max() - value[main].min()) < 0.5
            equal = calm and float(value[k].mean()) >= 0.88 * float(value[main].mean())
            break

    stretches: list[dict] = []
    for q, k in enumerate(who):
        if stretches and stretches[-1]["k"] == k:
            stretches[-1]["t1"] = min(dur, (q + 1) * step)
        else:
            stretches.append({"k": k, "t0": q * step, "t1": min(dur, (q + 1) * step)})
    stretches[-1]["t1"] = dur

    out: list[dict] = []
    for st in stretches:
        pts = [p for p in people[st["k"]] if st["t0"] - 0.01 <= p["t"] <= st["t1"] + 0.01]
        edges = [st["t0"], *(p["t"] for p in pts), st["t1"]]
        at = st["t0"]
        for t0, t1 in zip(edges, edges[1:]):
            if t1 - t0 >= 2.5:
                # Nobody there for a while: show the whole picture instead of an empty crop
                if t0 - at > 0.05:
                    out.append({"k": st["k"], "t0": at, "t1": t0, "points": [p for p in pts if at - 0.01 <= p["t"] <= t0 + 0.01]})
                out.append({"t0": t0, "t1": t1, "points": None})
                at = t1
        if st["t1"] - at > 0.05:
            out.append({"k": st["k"], "t0": at, "t1": st["t1"], "points": [p for p in pts if p["t"] >= at - 0.01]})
    for st in out:
        if st["points"]:
            st["points"] = _with_neighbours(people, st.pop("k"), value, st["points"], reach)
        if st["points"] is not None and (not st["points"] or (st["t1"] - st["t0"] < 1.5 and len(st["points"]) < 0.6 * (st["t1"] - st["t0"]) * data["fps"])):
            st["points"] = None
    merged: list[dict] = []
    for st in out:
        if merged and merged[-1]["points"] is None and st["points"] is None:
            merged[-1]["t1"] = st["t1"]
        else:
            merged.append(dict(st))
    followed = sum(st["t1"] - st["t0"] for st in merged if st["points"])
    if followed < 0.4 * dur:
        return nothing, pair, equal
    return merged, pair, equal


def _smooth(vals, k: int):
    if k < 1 or len(vals) < 3:
        return list(vals)
    pad = np.pad(np.asarray(vals, float), k, mode="edge")
    win = np.hanning(2 * k + 3)[1:-1]
    return list(np.convolve(pad, win / win.sum(), "valid"))


def camera_path(points: list[dict], t0: float, t1: float, reach: float) -> tuple[float, list[tuple[float, float]]]:
    """Virtual camera for one person. reach is the crop width (0..1). The body is centred, but the head always stays inside."""
    fps = 5.0
    grid = [t0 + i / fps for i in range(max(2, math.ceil((t1 - t0) * fps) + 1))]
    ts = [p["t"] for p in points]
    line = lambda key: np.interp(grid, ts, [p[key] for p in points])
    calm = lambda v: [sorted(v[max(0, i - 1):i + 2])[len(v[max(0, i - 1):i + 2]) // 2] for i in range(len(v))]
    hx, bx, hw = calm(line("hx")), calm(line("bx")), calm(line("hw"))
    half = reach / 2
    room = [min(0.48 * reach, (0.66 * w if w < 0.5 * reach else 0.5 * w) + 0.07 * reach) for w in hw]
    # Where a camera operator would aim: at the body, with the head close to the middle
    aim = [max(h - 0.2 * reach, min(h + 0.2 * reach, b)) for h, b in zip(hx, bx)]
    lo, hi = [h + m - half for h, m in zip(hx, room)], [h - m + half for h, m in zip(hx, room)]
    keep = lambda v: [max(l, min(u, x)) for x, l, u in zip(v, lo, hi)]
    # Hold still for small moves, glide for real ones
    slack, cam, x = 0.09 * reach, [], _median(aim[:max(3, int(fps))])
    for a in aim:
        x = max(a - slack, min(a + slack, x))
        cam.append(x)
    cam = keep(_smooth(cam, round(fps * 0.9)))
    cam = _smooth(cam, 1)
    cam = [max(half, min(1 - half, x)) for x in cam]
    if max(cam) - min(cam) < 0.012:
        return _median(cam), []
    # Keep only the points the movement needs
    use = {0, len(cam) - 1}
    while len(use) < 48:
        k = sorted(use)
        off = np.abs(np.interp(range(len(cam)), k, [cam[i] for i in k]) - np.array(cam))
        if off.max() < 0.003:
            break
        use.add(int(off.argmax()))
    return _median(cam), [(round(grid[i] - t0, 3), round(float(cam[i]), 4)) for i in sorted(use)]


# ---------------------------------------------------------------- framing
_SHOT_CACHE: dict = {}


def wide_aspect(out_w: int, out_h: int, src_w: int, src_h: int) -> float:
    return min(max(out_w / out_h, math.sqrt((out_w / out_h) * (src_w / src_h))), max(src_w / src_h, out_w / out_h))


def plan_shots(src: Path, a: float, b: float, src_w: int, src_h: int, fit_mode: str, tracking: bool,
               split_x: tuple, cache_key=None, job: str | None = None, out_w: int = 1080, out_h: int = 1920) -> list[dict]:
    """One framing decision per camera shot, or per person when the attention moves. fit | wide | full | split"""
    if fit_mode == "fit":
        return [{"start": a, "end": b, "kind": "fit"}]
    if not tracking or not body_nets():
        pair = (split_x[0] or 0.28, split_x[1] or 0.72)
        kind = {"wide_crop": "wide", "podcast_split": "split"}.get(fit_mode, "full")
        return [{"start": a, "end": b, "kind": kind, "x": 0.5, "path": [], "pair": pair}]

    key = (cache_key, round(b - a, 3), src_w, src_h)
    if cache_key is None or key not in _SHOT_CACHE:
        found = [(s - a, e - a, watch_people(src, s, e, src_w, src_h, job)) for s, e in detect_scene_cuts(src, a, b, job=job)]
        if len(_SHOT_CACHE) > 60:
            _SHOT_CACHE.clear()
        _SHOT_CACHE[key] = found
    crop_kind = "wide" if fit_mode == "wide_crop" else "full"
    aspect = wide_aspect(out_w, out_h, src_w, src_h) if crop_kind == "wide" else out_w / out_h
    reach = min(1.0, aspect / (src_w / src_h))
    shots = []
    for s, e, data in _SHOT_CACHE[key]:
        stretches, pair, equal = pick_subject(data, reach)
        base = {"start": s + a, "end": e + a, "x": 0.5, "path": [], "pair": pair, "y": None}
        if fit_mode == "podcast_split":
            if split_x[0] or split_x[1]:
                auto = pair or (0.28, 0.72)
                base["pair"] = pair = (split_x[0] or auto[0], split_x[1] or auto[1])
            if pair:
                shots.append({**base, "kind": "split"})
                log(f"[FRAMING] {s:.1f}-{e:.1f}s: split, two people at {pair[0]:.2f} and {pair[1]:.2f}")
                continue
        if (fit_mode == "podcast_cut" and pair) or (equal and reach < 0.95 * (pair[1] - pair[0]) + 0.1):
            shots.append({**base, "kind": "fit"})
            log(f"[FRAMING] {s:.1f}-{e:.1f}s: whole picture, two people")
            continue
        for st in stretches:
            shot = {**base, "start": a + s + st["t0"], "end": a + s + st["t1"], "kind": "fit"}
            if st["points"]:
                shot["kind"] = crop_kind
                shot["x"], shot["path"] = camera_path(st["points"], st["t0"], st["t1"], reach)
                shot["y"] = _median([p["hy"] for p in st["points"]])
                log(f"[FRAMING] {shot['start'] - a:.1f}-{shot['end'] - a:.1f}s: {crop_kind}, following the person at {shot['x']:.2f}")
            else:
                log(f"[FRAMING] {shot['start'] - a:.1f}-{shot['end'] - a:.1f}s: whole picture, nobody to follow with confidence")
            shots.append(shot)
        shots[-1]["end"] = e + a
    return shots


def close_camera(shots: list[dict]) -> None:
    """Bring the virtual camera back to its first position before a loop restarts."""
    first, last = shots[0], shots[-1]
    if first["kind"] != last["kind"] or first["kind"] not in {"full", "wide"}:
        return
    goal = first["path"][0][1] if first["path"] else first["x"]
    length = last["end"] - last["start"]
    path = last["path"] or [(0.0, last["x"]), (length, last["x"])]
    turn = max(0.0, length - 0.9)
    now = float(np.interp(turn, [t for t, _ in path], [x for _, x in path]))
    if abs(float(path[-1][1]) - goal) > 0.002:
        ease = lambda u: u * u * (3 - 2 * u)
        last["path"] = [p for p in path if p[0] < turn] + [(round(turn + 0.8 * u / 6, 3), round(now + (goal - now) * ease(u / 6), 4)) for u in range(7)]
    last["y"] = first["y"] if len(shots) > 1 and first.get("y") is not None else last.get("y")


def _even(v: float) -> int:
    return max(2, int(v) // 2 * 2)


def _window(src_w: int, src_h: int, aspect: float, x: float, path=(), zoom: float = 1.0, head_y: float | None = None) -> str:
    """Largest crop of this shape, centred on x. Taller sources keep more of the top, where heads are."""
    cw, ch = (src_h * aspect, src_h) if src_w / src_h >= aspect else (src_w, src_w / aspect)
    cw, ch = min(_even(cw / zoom), src_w), min(_even(ch / zoom), src_h)
    pos = lambda v: max(0.0, min(src_w - cw, v * src_w - cw / 2))
    expr = f"{pos(x):.0f}"
    if path and cw < src_w:
        expr = f"{pos(path[-1][1]):.1f}"
        for (t0, x0), (t1, x1) in reversed(list(zip(path, path[1:]))):
            p0, p1 = pos(x0), pos(x1)
            expr = f"if(lt(t,{t1:.2f}),{p0:.1f}+{(p1 - p0) / max(0.01, t1 - t0):.2f}*max(0,t-{t0:.2f}),{expr})"
    y = (src_h - ch) * 0.3 if head_y is None else max(0.0, min(src_h - ch, head_y * src_h - ch * 0.36))
    return f"crop={cw}:{ch}:'{expr}':{y:.0f}:exact=1"


def clean_backdrop(value: str | None) -> str:
    """What fills the empty space around the video: "black", or "blur@<blur>@<darkness>" for the same video behind it."""
    m = re.fullmatch(r"blur@(\d{1,3})@(\d{1,3})", str(value or ""))
    return f"blur@{max(5, min(100, int(m[1])))}@{min(80, int(m[2]))}" if m else "black"


def build_stage(shots: list[dict], a: float, dur: float, out_w: int, out_h: int, src_w: int, src_h: int, fps: str, backdrop: str = "black") -> list[str]:
    n = len(shots)
    fc = ["[0:v]split=%d%s" % (n, "".join(f"[si{k}]" for k in range(n)))]
    pad = f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=0x050505"
    def place(k: int, before: str, aspect: float, tail: str, long: float) -> list[str]:
        """The whole picture inside the frame, with the chosen background around it."""
        if backdrop == "black" or min(out_w / out_h, aspect) / max(out_w / out_h, aspect) > 0.99:
            return [f"{before}{pad}{tail}"]
        _, blur, dark = backdrop.split("@")
        light = 1 - int(dark) / 100
        # Blurred on a small copy: it looks the same and costs little time
        bw, bh = _even(out_w / 6), _even(out_h / 6)
        sigma = (8 + 0.9 * int(blur)) * out_w / 1080 / 6
        return [f"{before}fps={fps},split=2[bf{k}][bb{k}]",
                f"[bb{k}]scale={bw}:{bh}:force_original_aspect_ratio=increase:force_divisible_by=2:flags=area,crop={bw}:{bh},format=yuv420p,gblur=sigma={sigma:.2f}:steps=3,"
                f"lutyuv=y='minval+(val-minval)*{light:.2f}':u='128+(val-128)*{light:.2f}':v='128+(val-128)*{light:.2f}',scale={out_w}:{out_h}:flags=bicubic,setsar=1[bg{k}]",
                f"[bf{k}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos,setsar=1[fg{k}]",
                f"[bg{k}][fg{k}]overlay=(W-w)/2:(H-h)/2:eof_action=repeat,tpad=stop=3:stop_mode=clone,trim=duration={long:.3f}{tail}"]

    for k, sh in enumerate(shots):
        s = max(0.0, sh["start"] - a)
        head = f"[si{k}]trim=start={s:.3f}:end={max(s + 0.1, sh['end'] - a):.3f},setpts=PTS-STARTPTS,"
        tail = f",setsar=1,fps={fps}[so{k}]"
        if sh["kind"] == "fit":
            fc += place(k, head, src_w / src_h, tail, max(0.1, sh["end"] - a - s))
        elif sh["kind"] == "wide":
            aspect = wide_aspect(out_w, out_h, src_w, src_h)
            fc += place(k, f"{head}{_window(src_w, src_h, aspect, sh['x'], sh['path'], head_y=sh.get('y'))},", aspect, tail, max(0.1, sh["end"] - a - s))
        elif sh["kind"] == "split":
            top_h = _even(out_h / 2)
            left, right = sh["pair"]
            half = out_w / top_h / (src_w / src_h)
            zoom = max(1.0, min(1.25, half / max(0.05, 1.6 * abs(right - left))))
            fc.append(f"{head}split=2[pt{k}][pb{k}]")
            for lbl, x, ph in (("pt", left, top_h), ("pb", right, out_h - top_h)):
                fc.append(f"[{lbl}{k}]{_window(src_w, src_h, out_w / ph, x, (), zoom)},scale={out_w}:{ph}:flags=lanczos,setsar=1[{lbl}s{k}]")
            fc.append(f"[pts{k}][pbs{k}]vstack=inputs=2{tail}")
        else:
            fc.append(f"{head}{_window(src_w, src_h, out_w / out_h, sh['x'], sh['path'], head_y=sh.get('y'))},scale={out_w}:{out_h}:flags=lanczos{tail}")
    fc.append("".join(f"[so{k}]" for k in range(n)) + f"concat=n={n}:v=1:a=0,trim=duration={dur:.3f},setpts=PTS-STARTPTS[stage]")
    return fc


def save_caption_pack_tmp(
    job_id: str,
    clip_index: int,
    top_text: str,
    transcript: str = "",
    why: str = "",
    hashtags: str = "#shorts #reels #tiktok #viral",
) -> str:
    job_dir = TMP_JOBS_DIR / str(job_id)
    job_dir.mkdir(parents=True, exist_ok=True)
    hook = (top_text or "Watch this until the end").strip()
    clean_why = "" if (why or "").strip().lower().startswith("local peak:") else (why or "").strip()
    body = (clean_why or (transcript[:180].strip() if transcript else "")).strip()
    pack_parts = [p for p in [hook, body, hashtags] if p]
    pack_text = "\n\n".join(pack_parts)
    try:
        (job_dir / f"clip_{clip_index}_pack.json").write_text(
            json.dumps(
                {
                    "top_text": hook,
                    "caption_pack": pack_text,
                    "hashtags": hashtags,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        log(f"[TMP] Could not write caption pack for {job_id} clip {clip_index}: {exc}")
    return pack_text


def _clean_single_hook(raw: str) -> str:
    txt = re.sub(r"^\s*[-*•\d.)]+\s*", "", (raw or "").strip())
    txt = re.sub(r"\s+", " ", txt).strip(" \"'`.,;:!-")
    if len(txt) > 52:
        txt = txt[:49].rsplit(" ", 1)[0].strip() or txt[:49].strip()
    if txt:
        txt = txt[0].upper() + txt[1:]
    return txt


# ---------------------------------------------------------------- Ollama
class OllamaUnavailable(RuntimeError):
    pass


def ollama_url() -> str:
    return (os.getenv("OLLAMA_URL") or "http://host.docker.internal:11434").rstrip("/")


def ollama_status() -> dict:
    """Installed chat models and the one used by default: the most capable up to about 9B."""
    try:
        with urllib.request.urlopen(f"{ollama_url()}/api/tags", timeout=4) as resp:
            models = json.loads(resp.read().decode("utf-8")).get("models") or []
    except Exception as exc:
        return {"ok": False, "model": "", "models": [], "error": f"Ollama is not reachable ({exc})."}
    sized = []
    for m in models:
        name = str(m.get("name") or "")
        if not name or re.search(r"embed|bge|vision|[-:]vl|llava|whisper", name, re.I):
            continue
        size = re.match(r"([\d.]+)\s*([BM])", str((m.get("details") or {}).get("parameter_size") or ""))
        sized.append((float(size.group(1)) / (1000 if size.group(2) == "M" else 1) if size else 0.0, name))
    # Bigger first; at equal size a general model beats a coding one
    sized.sort(key=lambda m: (m[0], "coder" not in m[1].lower()), reverse=True)
    names = [n for _, n in sized]
    if not names:
        return {"ok": False, "model": "", "models": [], "error": "Ollama is running but has no text model. Run: ollama pull qwen2.5:7b"}
    wanted = (os.getenv("OLLAMA_MODEL") or "").strip()
    best = next((n for size, n in sized if size <= 9), names[-1])
    if wanted:
        best = next((n for n in names if n == wanted or n == f"{wanted}:latest"), best)
    return {"ok": True, "model": best, "models": names, "error": ""}


def clock(t: float) -> str:
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def job_model(job: str | None) -> str:
    """Model for this job, checked once so every step uses the same one."""
    J = JOBS.get(job or "", {})
    if "_ai" not in J:
        st = ollama_status()
        chosen = J.get("_wanted_model") or ""
        J["_ai"] = (chosen if chosen in st["models"] else st["model"], st["error"])
        J["_ai_all"] = st["models"]
        log(f"[AI] Using {J['_ai'][0] or 'no model'} (installed: {', '.join(st['models']) or 'none'})")
    model, error = J["_ai"]
    if not model:
        raise OllamaUnavailable(error)
    return model


def notice(job: str | None, text: str) -> None:
    """Shown on screen, so nothing falls back silently."""
    log(f"[NOTICE] {text}")
    if job in JOBS and text not in JOBS[job].setdefault("notices", []):
        JOBS[job]["notices"].append(text)


MOMENTS_SHAPE = {
    "type": "object", "required": ["clips"],
    "properties": {"clips": {"type": "array", "items": {
        "type": "object", "required": ["start", "end", "title", "score", "hook", "why"],
        "properties": {"start": {"type": "number"}, "end": {"type": "number"}, "title": {"type": "string"},
                       "score": {"type": "integer"}, "hook": {"type": "string"}, "why": {"type": "string"}}}}},
}
LINES_SHAPE = {"type": "object", "required": ["lines"], "properties": {"lines": {"type": "array", "items": {
    "type": "object", "required": ["n", "score"], "properties": {"n": {"type": "integer"}, "score": {"type": "number"}}}}}}
HOOKS_SHAPE = {"type": "object", "required": ["hooks"], "properties": {"hooks": {"type": "array", "items": {"type": "string"}}}}


def read_answer(text: str, key: str) -> list:
    """The list in the model's answer. An answer that broke off still gives the entries it had finished."""
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            data = data.get(key) or next((v for v in data.values() if isinstance(v, list)), [data] if "start" in data else [])
        return data if isinstance(data, list) else []
    except ValueError:
        pass
    items, decoder = [], json.JSONDecoder()
    pos = text.find("[") + 1
    while pos > 0:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        try:
            item, pos = decoder.raw_decode(text, pos)
        except ValueError:
            break
        items.append(item)
    return items


def ollama_list(job: str | None, system: str, user: str, key: str, temperature: float = 0.3, shape: dict | None = None, examples: list | None = None) -> list:
    """Ask, then ask again more strictly, then ask another installed model, before giving up."""
    first = job_model(job)
    others = [m for m in JOBS.get(job or "", {}).get("_ai_all", []) if m != first][:1]
    reason = ""
    plain = shape is None and key == "hooks"
    shape = shape or {"clips": MOMENTS_SHAPE, "lines": LINES_SHAPE}.get(key, HOOKS_SHAPE)
    for model, temp, penalty in [(first, temperature, 1.1), (first, 0.0, 1.3), *[(m, temperature, 1.15) for m in others]]:
        text, error = ollama_chat(job, model, system, user, shape, temp, penalty, examples)
        found = [x for x in read_answer(text, key) if isinstance(x, str if plain else dict)]
        if found:
            if error:
                log(f"[AI] {model} broke off ({error}); kept {len(found)} finished answer(s).")
            return found
        reason = f"{model}: {error or 'empty answer'}"
        log(f"[AI] No usable answer from {reason}")
    raise ValueError(reason)


def ollama_chat(job: str | None, model: str, system: str, user: str, shape: dict, temperature: float, penalty: float, examples: list | None = None) -> tuple[str, str]:
    """Returns (text, problem). Runs beside the job so Cancel works while the model is thinking."""
    limit = float(os.getenv("OLLAMA_TIMEOUT", "900"))
    body = {"model": model, "stream": True, "format": shape, "keep_alive": "15m",
            "options": {"temperature": temperature, "num_ctx": 4096, "num_predict": 1000, "repeat_penalty": penalty, "repeat_last_n": 128},
            "messages": [{"role": "system", "content": system}, *(examples or []), {"role": "user", "content": user}]}
    box: dict = {"text": ""}
    stop = threading.Event()

    def ask():
        try:
            req = urllib.request.Request(f"{ollama_url()}/api/chat", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=limit) as resp:
                for line in resp:
                    if stop.is_set():
                        return
                    if line.strip():
                        part = json.loads(line)
                        if part.get("error"):
                            raise RuntimeError(part["error"])
                        box["text"] += (part.get("message") or {}).get("content") or ""
            box["done"] = True
        except Exception as exc:
            box["error"] = exc

    worker = threading.Thread(target=ask, daemon=True)
    worker.start()
    deadline = time.time() + limit
    try:
        while worker.is_alive():
            check_cancelled(job)
            if time.time() > deadline:
                raise OllamaUnavailable(f"{model} took longer than {limit / 60:.0f} minutes.")
            worker.join(0.3)
    finally:
        stop.set()
    if "error" in box and isinstance(box["error"], OSError) and not box["text"]:
        raise OllamaUnavailable(f"{model} could not be reached: {box['error']}")
    return box["text"], str(box.get("error") or "")


# ---------------------------------------------------------------- loop, opening, quality check, results
_LEADS_ON = re.compile(r"^(because|so|and that is why|that is why|that's why|which is why|this is why|the reason is|which means|remember|"
                       r"parce que|c'est pourquoi|voil[àa] pourquoi|donc|la raison c'est que|ce qui veut dire que|"
                       r"porque|por eso|as[íi] que)$", re.I)
_COMMON = set("the a an and or but of to in on for with is are was were be been it its this that you your i my we our they he she not no do does did "
              "have has had can will would just so if as at by from what when who how why there here them then than all about get got one very really "
              "le la les un une des et ou mais de du dans en sur pour avec est sont ce cette ces que qui quoi je tu il elle on nous vous ils ne pas plus se "
              "son sa ses mon ma mes au aux par si tout y a ai as ont el los las una es son en con por para no se su lo".split())


def _content(text: str) -> set:
    return {t for t in re.findall(r"[\w']+", text.lower()) if len(t) > 2 and t not in _COMMON}


def _sentences(words, a: float, b: float) -> list[tuple[int, int]]:
    """(first word, last word) of every sentence spoken between a and b."""
    out, first = [], None
    for k in _span(a, b, words):
        first = k if first is None else first
        last = k + 1 >= len(words) or float(words[k + 1]["s"]) >= b
        if last or str(words[k]["w"]).rstrip('"').endswith((".", "!", "?", "…")) or float(words[k + 1]["s"]) - float(words[k]["e"]) > 0.9:
            out.append((first, k))
            first = None
    return out


def _say(words, i: int, j: int) -> str:
    return " ".join(str(words[k]["w"]).strip() for k in range(i, j + 1) if _tok(words[k]) not in FILLERS)


def rate_lines(job: str | None, question: str, lines: list[str]) -> dict[int, float]:
    """The AI's 0 to 10 for each numbered line. Empty when no AI can answer."""
    if not lines:
        return {}
    try:
        got = ollama_list(job, "You are a strict short-form video editor. " + question + " Score every numbered line from 0 to 10. Most lines deserve less than 6. "
                          'Reply in JSON only: {"lines":[{"n":1,"score":3}]}',
                          "\n".join(f"{n + 1}. {t}" for n, t in enumerate(lines)), "lines", temperature=0.0)
    except (OllamaUnavailable, ValueError) as exc:
        log(f"[EDIT] AI could not rate the lines, using the wording only: {exc}")
        return {}
    out = {}
    for x in got:
        try:
            if 1 <= int(x["n"]) <= len(lines):
                out[int(x["n"]) - 1] = max(0.0, min(10.0, float(x["score"])))
        except (KeyError, TypeError, ValueError):
            pass
    return out


def small_frames(src: Path, t: float, dur: float, fps: float = 25.0):
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-t", f"{max(0.04, dur):.3f}", "-i", str(src.resolve()),
                        "-vf", f"fps={fps},scale=96:54,format=gray", "-f", "rawvideo", "-"], capture_output=True, timeout=120)
    return np.frombuffer(r.stdout[:len(r.stdout) // 5184 * 5184], np.uint8).reshape(-1, 54, 96).astype(np.float32)


_NODS = set("got it okay ok yeah yep yes no nope right that's thats fair sure exactly mhm wow true cool alright nice good great really totally "
            "oui ouais non d'accord voilà exactement bon bien vrai carrément si claro vale exacto bueno".split())


def _is_nod(text: str) -> bool:
    """Short replies such as "Got it." or "Okay, that's fair." make a weak ending."""
    t = re.findall(r"[\w']+", text.lower().replace("’", "'"))
    return len(t) <= 4 and all(w in _NODS for w in t)


def _lead_before(words, k: int) -> tuple[int, int] | None:
    """The words spoken just before word k, as a short complete phrase that runs straight into it."""
    if k <= 0 or float(words[k]["s"]) - float(words[k - 1]["e"]) > 3.0:
        return None
    # The length of the speech itself; the pause after it does not count
    stop = float(words[k - 1]["e"])
    long = lambda i: stop - float(words[i]["s"])
    ends = lambda i: str(words[i]["w"]).rstrip('"').endswith((".", "!", "?", "…"))
    pick = None
    for i in range(k - 1, -1, -1):
        if long(i) > 6.0 or (i < k - 1 and float(words[i + 1]["s"]) - float(words[i]["e"]) > 1.5):
            break
        if (i == 0 or ends(i - 1)) and long(i) >= 0.8 and k - i >= 3 and not _is_nod(_say(words, i, k - 1)):
            pick = i
            break
    if pick is None:
        # One long sentence: start at a comma or at the longest breath
        some = [i for i in range(max(1, k - 30), k - 2) if 1.2 <= long(i) <= 5.0]
        if not some:
            return None
        pick = max(some, key=lambda i: (str(words[i - 1]["w"]).endswith((",", ";", ":")), float(words[i]["s"]) - float(words[i - 1]["e"])))
    return pick, k - 1


def make_loop(src: Path, clip: dict, words, limit_s: float, job: str | None, keep_end: bool = False) -> dict:
    """Close the loop. Best way: finish on what was said right before the clip starts, so the restart is the original recording.

    {"ok", "text", "lead": (start, end), "lead_words", "start"?, "end"?}
    """
    a, b = float(clip["start"]), float(clip["end"])
    words = [{q: v for q, v in w.items() if q not in {"cut", "keep"}} | ({"cut": True} if w.get("cut") else {}) for w in words or []]
    inside = [k for k in _span(a, b, words) if not words[k].get("cut")]
    if len(inside) < 6:
        return {"ok": False, "text": "There is not enough speech in this clip to build a loop."}
    plain = [{q: v for q, v in w.items() if q != "cut"} for w in words]
    out: dict = {"ok": True}
    if not keep_end:
        # Do not stop on "Got it" or "Okay, that's fair"
        lines = _sentences(plain, a, b)
        while len(lines) > 2 and _is_nod(_say(plain, *lines[-1])) and float(plain[lines[-2][1]]["e"]) - a >= 0.6 * (b - a):
            lines.pop()
            out["end"] = _tail_out(plain, lines[-1][1], b)
    first = inside[0]
    lead = _lead_before(plain, first)
    if lead is None and not keep_end:
        found = find_loop(src, clip, plain, limit_s, job)
        if found["ok"]:
            return found
        # The clip starts where the video starts: open on the second sentence and finish on the first one
        lines = _sentences(plain, a, b)
        if len(lines) >= 4 and not _SLOW.search(_say(plain, *lines[0])):
            nxt = lines[1][0]
            if nxt - inside[0] >= 3 and float(plain[nxt]["s"]) - float(plain[nxt - 1]["e"]) <= 1.2 and 0.8 <= float(plain[nxt - 1]["e"]) - a <= 6.0:
                first, lead = nxt, (inside[0], nxt - 1)
                out["start"] = _lead_in(plain, nxt)
    if lead is None:
        return {"ok": False, "text": "No loop is possible here: nothing is said right before the clip, and no ending leads back to its first line."}
    begin = out.get("start", a)
    stop = min(begin, float(plain[lead[1]]["e"]) + 0.45)
    out["lead"] = (_lead_in(plain, lead[0]), round(max(stop, float(plain[lead[1]]["e"])), 3))
    out["lead_words"] = [dict(plain[k], keep=True) if _tok(plain[k]) not in FILLERS else dict(plain[k]) for k in range(lead[0], lead[1] + 1)]
    bare = lambda t: t.strip().rstrip(" .,;:")
    said, back = _say(plain, *lead).split(), _say(plain, first, min(len(plain) - 1, first + 7))
    out["lead_text"] = " ".join(said)
    out["text"] = f"Ends on “{'… ' if len(said) > 12 else ''}{bare(' '.join(said[-12:]))}”, which runs straight into “{bare(back)}…”."
    return out


def apply_loop(clip: dict, found: dict) -> None:
    clip["_loop"] = found
    clip["opening"] = "loop"
    for key in ("start", "end"):
        if key in found:
            clip[key] = found[key]


def find_loop(src: Path, clip: dict, words, limit_s: float, job: str | None) -> dict:
    """Look for an ending whose words lead back into the opening line. {"ok", "text", "end"?, "picture"?}"""
    a, b = float(clip["start"]), float(clip["end"])
    lines = _sentences(words, a, min(b + 12.0, a + limit_s))
    inside = [ln for ln in lines if float(words[ln[1]]["e"]) <= b + 0.3]
    if not words or len(inside) < 2:
        return {"ok": False, "text": "There is not enough speech in this clip to build a loop."}
    first = _say(words, *lines[0])
    shortest = max(6.0, 0.6 * (b - a))
    options = []
    for i, j in lines[1:]:
        if float(words[j]["e"]) - a >= shortest:
            options.append({"i": i, "k": j, "tie": 0})
        # Stopping right after "that is why..." makes the opening line finish the sentence
        for n in (1, 2, 3, 4):
            k = i + n - 1
            if k < j and _LEADS_ON.match(_say(words, i, k).strip(" ,.")) and float(words[k]["e"]) - a >= shortest:
                options.append({"i": max(i - 6, lines[0][1] + 1), "k": k, "tie": 3})
    options = sorted(options, key=lambda o: abs(float(words[o["k"]]["e"]) - b))[:8]
    if not options:
        return {"ok": False, "text": "No sentence in this clip leads back to its first line."}
    said = [_say(words, max(o["i"], o["k"] - 22), o["k"]) for o in options]
    marks = rate_lines(job, f'A clip repeats by itself: right after its last words, the viewer hears the opening line again. The opening line is: "{first}". '
                            "How naturally does each ending below run into that opening line, as one continuous thought?", said)
    best, top = None, 0.0
    for n, o in enumerate(options):
        shared = len(_content(said[n]) & _content(first))
        rough = 5.0 * (o["tie"] > 0) + min(4, 2 * shared) + (3 if said[n].endswith("?") and not first.endswith("?") else 0)
        mark = (0.7 * marks[n] + 0.3 * min(10, rough) + o["tie"] * 0.7) if n in marks else rough
        if mark > top:
            best, top = n, mark
    if best is None or top < 5.0:
        return {"ok": False, "text": "No ending here leads back to the first line, so this clip was not turned into a loop."}
    k = options[best]["k"]
    end = _tail_out(words, k, b + 12.0)
    bare = lambda t: t.rstrip(" .,;:")
    out = {"ok": True, "end": end, "text": f"Ends on “{bare(_say(words, max(options[best]['i'], k - 9), k))}”, then restarts on “{bare(' '.join(first.split()[:9]))}”."}
    if options[best]["tie"]:
        return out
    # Of the last few pictures before anybody speaks again, stop on the one closest to the opening picture
    nxt = float(words[k + 1]["s"]) if k + 1 < len(words) else end + 0.5
    lo, hi = float(words[k]["e"]) + 0.04, min(float(words[k]["e"]) + 0.5, nxt - 0.02)
    try:
        if hi - lo > 0.08:
            start, tail = small_frames(src, a, 0.04)[0], small_frames(src, lo, hi - lo)
            if len(tail):
                out["end"] = round(lo + (int(np.abs(tail - start).mean(axis=(1, 2)).argmin()) + 1) / 25.0, 3)
    except Exception as exc:
        log(f"[LOOP] Picture comparison skipped: {exc}")
    return out


def picture_jump(src: Path, a: float, b: float) -> float:
    """How different the last picture is from the first, 0 to 1."""
    try:
        x, y = small_frames(src, a, 0.04)[0], small_frames(src, b - 0.08, 0.06)[-1]
        return float(np.sqrt(((x - y) ** 2).mean()) / 255)
    except Exception:
        return 1.0


def find_teaser(clip: dict, words, job: str | None) -> dict | None:
    """The strongest short line that comes later in the clip, to be shown first. None when the clip already opens well."""
    a, b = float(clip["start"]), float(clip["end"])
    lines = _sentences(words, a, b) if words else []
    if len(lines) < 4:
        return None
    opening = _say(words, *lines[0])
    options = []
    for i, j in lines[1:]:
        # Long sentences: take the part before or after a comma
        parts = [(i, j)]
        commas = [k for k in range(i, j) if str(words[k]["w"]).endswith((",", ";", ":"))]
        parts += [(i, k) for k in commas] + [(k + 1, j) for k in commas]
        parts = [(p, q) for p, q in parts if q - p >= 2 and 0.8 <= float(words[q]["e"]) - float(words[p]["s"]) <= 3.4]
        if parts and float(words[i]["s"]) - a >= 3.0:
            options.append(max(parts, key=lambda p: (hook_strength(_say(words, *p)), p[1] - p[0])))
    if not options:
        return None
    options = sorted(options, key=lambda p: -hook_strength(_say(words, *p)))[:7]
    said = [_say(words, *p) for p in options]
    marks = rate_lines(job, "The clip will open on one short line taken from later in the speech. How strongly would each line, heard with no context, "
                            "make a stranger stop scrolling and want the story? Vague lines and lines that need context score low.", [opening, *said])
    weak = lambda text: 3.0 if re.match(r"^(and|so|but|because|then|or|et|donc|mais|parce|alors|puis|ou|y|pero|porque|entonces)\b", text, re.I) else 0.0
    mark = lambda text, n: -weak(text) + rating(text, n)
    rating = lambda text, n: 0.65 * marks[n] + 0.35 * (5 + hook_strength(text) / 4) if n in marks else 5 + hook_strength(text) / 4
    base = mark(opening, 0)
    n = max(range(len(said)), key=lambda n: mark(said[n], n + 1))
    if mark(said[n], n + 1) < max(6.0, base + 0.9):
        return None
    p, q = options[n]
    return {"start": _lead_in(words, p), "end": _tail_out(words, q, float(words[q]["e"]) + 0.12), "text": said[n]}


def plan_opening(src: Path, clip: dict, words, want_loop: bool, want_strong: bool, limit_s: float, job: str | None) -> None:
    """Choose plain, loop or strong for one clip. A loop needs the clip to start on its own first line, so the two never mix."""
    clip["opening"] = "plain"
    clip["opening_note"] = ""
    if not words:
        return
    if want_loop:
        found = make_loop(src, clip, words, limit_s, job)
        clip["opening_note"] = found["text"]
        if found["ok"]:
            clip["_plain"] = (clip["start"], clip["end"])
            apply_loop(clip, found)
            return
    if want_strong:
        clip["_teaser"] = teaser = find_teaser(clip, words, job)
        if teaser:
            clip["opening"] = "strong"
            clip["opening_note"] = f"Opens on “{teaser['text'].rstrip(' .,;:')}”."
        elif not want_loop:
            clip["opening_note"] = "Already opens on its strongest line."


# Quality check: looks at the finished framing, sound and words of one clip
CHECK_FPS, CHECK_H = 4, 480


def text_boxes(kw: dict, words, out_w: int, out_h: int) -> dict:
    """Where the hook and the captions sit, 0..1: (left, top, right, bottom)."""
    boxes = {}
    hook = re.sub(r"\s+", " ", kw.get("top_text") or "").strip()
    if hook:
        size = max(18, round((38 if len(hook) > 50 else 44 if len(hook) > 28 else 52) * out_w / 1080 * max(0.6, min(1.8, kw.get("top_text_scale_pct", 100) / 100))))
        lines = textwrap.wrap(hook, width=max(12, min(28, int(out_w * 0.82 / max(10, size * 0.56))))) or [hook]
        wide, tall = min(out_w, max(map(len, lines)) * size * 0.62), len(lines) * round(size * 1.32)
        x, y = out_w * (kw.get("top_x_pct") or 50) / 100, min(out_h - tall - 8, out_h * (kw.get("top_y_pct") or 17) / 100)
        boxes["hook"] = (max(0, (x - wide / 2) / out_w), y / out_h, min(1, (x + wide / 2) / out_w), (y + tall) / out_h)
    if words:
        size = max(24, round(66 * out_h / 1920 * max(0.6, min(1.8, kw.get("caption_scale_pct", 100) / 100))))
        wide, tall = min(out_w * 0.93, 13 * size * 0.62 + 24), size * 1.15 + 24
        x, y = out_w * kw.get("caption_x_pct", 50) / 100, out_h * kw.get("caption_y_pct", 73) / 100
        boxes["captions"] = ((x - wide / 2) / out_w, (y - tall / 2) / out_h, (x + wide / 2) / out_w, (y + tall / 2) / out_h)
    return boxes


def loudness(path: Path) -> float | None:
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path.resolve()), "-vn", "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace", timeout=300)
    m = re.findall(r"I:\s+(-?[\d.]+|-inf) LUFS", r.stderr)
    return None if not m else (-99.0 if m[-1] == "-inf" else float(m[-1]))


def check_clip(clip: dict, words, report: dict, out: Path, kw: dict) -> list[dict]:
    """Problems a viewer would notice, each with the change that fixes it."""
    issues: list[dict] = []
    add = lambda name, text, fix, change: issues.append({"id": name, "text": text, "fix": fix, "change": change})
    raw, (cw, ch) = report.get("raw") or b"", report.get("size") or (0, 0)
    frames = np.frombuffer(raw[:len(raw) // max(1, cw * ch * 3) * cw * ch * 3], np.uint8).reshape(-1, ch, cw, 3) if raw and cw else []

    # Black pictures
    dark = [int(f[::4, ::4].max()) < 34 for f in frames]
    runs, at = [], None
    for k, v in enumerate([*dark, False]):
        if v and at is None:
            at = k
        elif not v and at is not None:
            if k - at >= 2:
                runs.append((at / CHECK_FPS, k / CHECK_FPS))
            at = None
    if runs and len(dark) and sum(dark) < 0.8 * len(dark):
        drops = []
        for t0, t1 in runs:
            for o0, o1, s0 in report.get("map") or []:
                lo, hi = max(o0, t0 - 0.12), min(o1, t1 + 0.12)
                if hi - lo > 0.2:
                    drops.append([round(s0 + lo - o0, 2), round(s0 + hi - o0, 2)])
        total = sum(t1 - t0 for t0, t1 in runs)
        add("black", f"Black picture for {total:.1f} s, at {clock(runs[0][0])}.", "Cut it out", {"drops": drops})

    # Heads and text
    faces = []
    for f in frames[::2]:
        faces.append([(o["x"] / cw, o["y"] / ch, (o["x"] + o["w"]) / cw, (o["y"] + o["h"]) / ch) for o in find_faces(np.ascontiguousarray(f)) if o["w"] >= 0.07 * cw])
    seen = [fs for fs in faces if fs]
    if len(seen) >= 3:
        big = lambda fs: max(fs, key=lambda q: (q[2] - q[0]) * (q[3] - q[1]))
        cut = sum(1 for fs in seen if big(fs)[0] < 0.0 or big(fs)[2] > 1.0)
        mode = kw.get("fit_mode", "fit")
        if cut >= 0.15 * len(seen) and mode != "fit":
            wider = "wide_crop" if mode in {"crop", "podcast_cut"} else "fit"
            add("face_cut", f"A face touches the edge of the picture in {100 * cut // len(seen)}% of the clip.",
                "Show more of the picture", {"fit_mode": wider})
        boxes = text_boxes(kw, words if kw.get("captions", True) else None, *report["out"])

        def covers(box):
            bad = 0
            for fs in seen:
                size = lambda q: (q[2] - q[0]) * (q[3] - q[1])
                bad += any(max(0, min(q[2], box[2]) - max(q[0], box[0])) * max(0, min(q[3], box[3]) - max(q[1], box[1])) > 0.05 * size(q)
                           for q in fs if size(q) >= 0.4 * size(big(fs)))
            return bad / len(seen)

        for name, key, label, spots in (("hook", "top_y_pct", "The hook text", (8, 11, 14, 17, 22, 62, 66, 70, 84)),
                                        ("captions", "caption_y_pct", "The captions", (73, 77, 68, 80, 64, 60, 84, 24, 20))):
            box = boxes.get(name)
            if not box or covers(box) < 0.25:
                continue
            tall, other = box[3] - box[1], boxes.get("captions" if name == "hook" else "hook")
            best = None
            for y in spots:
                top = y / 100 - (tall / 2 if name == "captions" else 0)
                trial = (box[0], top, box[2], top + tall)
                if trial[3] > 0.97 or trial[1] < 0.03 or (other and trial[1] < other[3] + 0.01 and trial[3] > other[1] - 0.01):
                    continue
                score = covers(trial)
                if best is None or score < best[0] - 0.05:
                    best = (score, y)
            text = f"{label} cover{'s' if name == 'hook' else ''} a face in {round(100 * covers(box))}% of the clip."
            if best and best[0] < 0.6 * covers(box):
                add(f"{name}_over_face", text, "Move the text", {key: float(best[1])})
            else:
                add(f"{name}_over_face", text, "Make the text smaller", {"top_text_scale_pct" if name == "hook" else "caption_scale_pct": 70.0})

    # Words at both ends
    if words:
        kept = [k for k in _span(float(clip["start"]), float(clip["end"]), words) if not words[k].get("cut")]
        full = lambda k: str(words[k]["w"]).rstrip('"').endswith((".", "!", "?", "…")) or k + 1 >= len(words) or float(words[k + 1]["s"]) - float(words[k]["e"]) > 0.5
        if len(kept) > 6 and any(str(w["w"]).endswith((".", "?", "!")) for w in words):
            k, a, b = kept[-1], float(clip["start"]), float(clip["end"])
            looped = clip.get("opening") == "loop"
            chopped = float(words[k]["e"]) - b > 0.06
            if chopped or (not full(k) and not looped):
                ahead = next((q for q in range(k, min(len(words), k + 40)) if full(q)), None)
                behind = next((q for q in range(k - 1, kept[0] + 5, -1) if full(q)), None)
                if ahead is not None and float(words[ahead]["e"]) - b <= 6.0:
                    last = ahead
                else:
                    last = behind if behind is not None and float(words[behind]["e"]) - a >= 0.6 * (b - a) else ahead
                if last is not None:
                    add("ending", f"The last word, “{str(words[k]['w']).strip()}”, is cut off." if chopped else f"The clip stops in the middle of a sentence, after “{_say(words, max(kept[0], k - 3), k)}”.",
                        "Finish the sentence" if last >= k else "End one sentence earlier", {"last": last})

    # Sound
    level = report.get("lufs")
    if level is not None:
        if level <= -60:
            if not report.get("silent"):
                add("sound", "This part of the video has no sound.", "", {})
        elif level < -19:
            gain = round(min(24.0, -14.5 - level + float(clip.get("gain") or 0)), 1)
            more = gain > float(clip.get("gain") or 0) + 0.5
            add("sound", f"The sound is low ({level:.0f} LUFS; networks play at about -14)." + ("" if more else " It is already boosted as far as it can go."),
                "Make it louder" if more else "", {"gain": gain} if more else {})
    return issues


# Results: what you typed in after posting, and what the app learns from it
RESULTS = DATA / "_results.json"
_RESULTS_LOCK = threading.Lock()
LEARN_FROM = 20


def load_results() -> dict:
    try:
        return json.loads(RESULTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_results(rows: dict) -> None:
    tmp = RESULTS.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    tmp.replace(RESULTS)


def remember_clip(job: str, clip: dict, transcript: str) -> None:
    """Keep what the clip was made of, so numbers can be added days later."""
    with _RESULTS_LOCK:
        rows = load_results()
        old = rows.get(f"{job}-{clip['index']}", {})
        rows[f"{job}-{clip['index']}"] = {
            **old, "made": old.get("made") or time.time(), "title": clip.get("top_text") or clip.get("title") or f"Clip {clip['index'] + 1}",
            "first": " ".join(transcript.split()[:16]), "said": transcript[:1500], "seconds": clip.get("duration"),
            "opening": clip.get("opening", "plain"), "url": clip.get("url"),
        }
        # Clips that were never posted do not pile up for ever
        spare = sorted((k for k, r in rows.items() if r.get("views") is None), key=lambda k: rows[k]["made"])
        for k in spare[:-300]:
            rows.pop(k)
        save_results(rows)


def _traits(row: dict) -> dict[str, float]:
    hook, first, sec = str(row.get("title") or ""), str(row.get("first") or ""), float(row.get("seconds") or 20)
    return {
        "Hook text is a question": float("?" in hook),
        "Hook text has a number": float(bool(re.search(r"\d", hook))),
        "Hook text uses a strong word": float(bool(_STRONG.search(hook))),
        "First words are strong": float(hook_strength(first) >= 6),
        "Opens slowly (hello, so, okay)": float(bool(_SLOW.search(first))),
        "Shorter than 20 seconds": float(sec < 20),
        "Longer than 32 seconds": float(sec > 32),
        "Strongest line first": float(row.get("opening") == "strong"),
        "Loop": float(row.get("opening") == "loop"),
    }


def _vectors(rows: list[dict], vocab: list[str] | None = None):
    texts = [_content(f"{r.get('title') or ''} {r.get('said') or ''}") for r in rows]
    if vocab is None:
        count: dict = {}
        for t in texts:
            for w in t:
                count[w] = count.get(w, 0) + 1
        vocab = sorted(w for w, n in count.items() if 2 <= n <= 0.7 * len(rows))
    style = np.array([list(_traits(r).values()) for r in rows], float)
    place = {w: k for k, w in enumerate(vocab)}
    topic = np.zeros((len(rows), len(vocab)))
    for i, t in enumerate(texts):
        for w in t:
            if w in place:
                topic[i, place[w]] = 1.0
    topic /= np.maximum(1.0, np.linalg.norm(topic, axis=1, keepdims=True))
    return style, topic, vocab


def _success(row: dict) -> float:
    """Views count most (on a log scale); watch time adds to it when it was entered."""
    score = math.log10(1 + float(row["views"]))
    if row.get("watch") and row.get("seconds"):
        score += 0.6 * min(1.5, float(row["watch"]) / float(row["seconds"]))
    return score


def learn() -> dict:
    """What your own numbers say. No score is given before there are enough clips and the pattern holds up."""
    rows = [r for r in load_results().values() if r.get("views") is not None]
    out = {"count": len(rows), "needed": LEARN_FROM, "ready": False, "lines": [], "message": ""}
    if len(rows) < LEARN_FROM:
        out["message"] = f"Still learning: {len(rows)} of {LEARN_FROM} posted clips have numbers."
        return out
    y = np.array([_success(r) for r in rows])
    style, topic, vocab = _vectors(rows)
    mean, spread = style.mean(axis=0), np.maximum(0.15, style.std(axis=0))
    X = np.hstack([(style - mean) / spread / 3, topic])
    K = X @ X.T + 1.0
    # Leave one out: guess every clip from the others, then see if the guesses follow the real numbers
    H = K @ np.linalg.inv(K + 1.5 * np.eye(len(y)))
    yc = y - y.mean()
    guess = yc - (yc - H @ yc) / np.maximum(1e-6, 1 - np.diag(H))
    trust = float(np.corrcoef(guess, yc)[0, 1]) if guess.std() > 1e-9 and yc.std() > 1e-9 else 0.0
    out["trust"] = round(trust, 2)
    names = list(_traits(rows[0]))
    raw = np.array([math.log10(1 + float(r["views"])) for r in rows])
    for k, name in enumerate(names):
        with_it, without = raw[style[:, k] > 0.5], raw[style[:, k] <= 0.5]
        if len(with_it) >= 5 and len(without) >= 5:
            times = 10 ** float(np.median(with_it) - np.median(without))
            noise = math.sqrt(with_it.var(ddof=1) / len(with_it) + without.var(ddof=1) / len(without))
            if abs(with_it.mean() - without.mean()) > 2.5 * noise and not 0.77 < times < 1.3:
                out["lines"].append({"trait": name, "times": round(times, 1) if times >= 1 else round(times, 2), "clips": len(with_it)})
    out["lines"].sort(key=lambda q: -abs(math.log(q["times"])))
    out["lines"] = out["lines"][:4]
    if trust < 0.3:
        out["message"] = f"{len(rows)} clips have numbers, but no clear pattern yet. Scores stay as they are until there is one."
        return out
    out.update(ready=True, message=f"Learned from {len(rows)} of your clips.",
               _model=(np.linalg.solve(K + 1.5 * np.eye(len(y)), yc), X, mean, spread, vocab, np.sort(H @ yc)))
    return out


def audience_score(model: dict, row: dict) -> int | None:
    """1 to 99: where this clip would stand among your own posted clips."""
    if not model.get("_model"):
        return None
    w, X, mean, spread, vocab, ranks = model["_model"]
    style, topic, _ = _vectors([row], vocab)
    x = np.hstack([(style - mean) / spread / 3, topic])
    g = float(((x @ X.T + 1.0) @ w)[0])
    return int(max(1, min(99, round(100 * float(np.searchsorted(ranks, g)) / len(ranks)))))


# A made-up campaign that shows what a profile looks like. It can be changed or deleted in the studio.
FIRST_CAMPAIGNS = json.loads(r"""[
 {
  "id": "example-podcast",
  "name": "Example Podcast: The Coffee Episode",
  "platforms": [
   "tiktok",
   "instagram",
   "youtube"
  ],
  "tags": {
   "tiktok": "@examplepodcast",
   "instagram": "@examplepodcast",
   "youtube": "@examplepodcast"
  },
  "youtube_tag_in": "title",
  "credit": "From the Example Podcast. Out now.",
  "must_include": [
   "Example Podcast"
  ],
  "disclosure": "#Ad",
  "only_disclosure": true,
  "hashtags": "",
  "min_seconds": 10,
  "max_seconds": 60,
  "keep_days": 30,
  "starts": "",
  "ends": "",
  "english_only": true,
  "hook_required": true,
  "no_logo": true,
  "no_split": true,
  "both_speakers": false,
  "keep_order": false,
  "bleep": true,
  "no_cover": false,
  "banned": [
   "miracle"
  ],
  "tone": "Curious and friendly.",
  "checklist": [
   "Use only the official episode.",
   "Keep likes and views visible."
  ]
 }
]""")


# ---------------------------------------------------------------- campaigns
CAMPAIGNS = DATA / "_campaigns.json"
_CAMPAIGN_LOCK = threading.Lock()
PLATFORMS = {"tiktok": "TikTok", "instagram": "Instagram", "youtube": "YouTube Shorts"}
DISCLOSURES = ("#Ad", "#Advertisement", "#Sponsored")


class Campaign(BaseModel):
    id: str = ""
    name: str = ""
    platforms: list[str] = ["tiktok", "instagram", "youtube"]
    tags: dict[str, str] = {}
    youtube_tag_in: str = "description"
    credit: str = ""
    must_include: list[str] = []
    disclosure: str = ""
    only_disclosure: bool = False
    hashtags: str = ""
    min_seconds: float = 0
    max_seconds: float = 0
    keep_days: int = 0
    starts: str = ""
    ends: str = ""
    english_only: bool = False
    hook_required: bool = False
    no_logo: bool = False
    no_split: bool = False
    both_speakers: bool = False
    keep_order: bool = False
    bleep: bool = False
    no_cover: bool = False
    banned: list[str] = []
    tone: str = ""
    checklist: list[str] = []


def _tidy_campaign(c: dict) -> dict:
    c = Campaign(**c).model_dump()
    line = lambda t, n: re.sub(r"[ \t]+", " ", str(t)).strip()[:n]
    c["name"] = line(c["name"], 120) or "Campaign"
    c["platforms"] = [p for p in PLATFORMS if p in c["platforms"]] or list(PLATFORMS)
    c["tags"] = {p: "@" + line(c["tags"].get(p, ""), 60).lstrip("@") if line(c["tags"].get(p, ""), 60).lstrip("@") else "" for p in PLATFORMS}
    c["youtube_tag_in"] = "title" if c["youtube_tag_in"] == "title" else "description"
    c["credit"] = "\n".join(line(t, 300) for t in c["credit"].splitlines() if t.strip())
    c["disclosure"] = ("#" + line(c["disclosure"], 40).lstrip("#")) if line(c["disclosure"], 40).lstrip("#") else ""
    for key, most in (("must_include", 12), ("banned", 80), ("checklist", 60)):
        c[key] = list(dict.fromkeys(line(t, 400) for t in c[key] if str(t).strip()))[:most]
    for key in ("min_seconds", "max_seconds", "keep_days"):
        c[key] = max(0, c[key])
    for key in ("starts", "ends"):
        c[key] = c[key] if re.fullmatch(r"\d{4}-\d\d-\d\d", c[key]) else ""
    return c


def load_campaigns() -> dict:
    try:
        return json.loads(CAMPAIGNS.read_text(encoding="utf-8"))
    except OSError:
        rows = {}
        for c in FIRST_CAMPAIGNS:
            rows[c["id"]] = _tidy_campaign(c)
        return rows
    except ValueError:
        return {}


def _save_json(path: Path, data) -> None:
    tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=float), encoding="utf-8")
    tmp.replace(path)


def _is_no(text: str) -> bool:
    return bool(re.search(r"\b(no|not|never|don't|do not|cannot|without)\b", text, re.I))


def read_rules(text: str) -> dict:
    """Turn pasted campaign rules into a profile. What the studio cannot check itself goes to the checklist."""
    text = re.sub(r"<#\d+>", "the campaign channel", text.replace("\r", "").replace("’", "'"))
    low = text.lower()
    out: dict = {"checklist": []}
    m = re.search(r"welcome to the (.+?) campaign", text, re.I) or re.search(r"^\W*(.+?) campaign\b", text, re.I | re.M)
    name = m.group(1).strip() if m else ""
    out["name"] = name
    out["platforms"] = [p for p, q in (("tiktok", "tiktok"), ("instagram", "instagram"), ("youtube", "youtube")) if q in low] or list(PLATFORMS)
    m = re.search(r"minimum (?:video )?(?:length|duration)\s*[:=]?\s*(\d+)", low) or re.search(r"min duration\s*\n+\s*(\d+)", low)
    out["min_seconds"] = float(m.group(1)) if m else 0
    m = re.search(r"maximum (?:video )?(?:length|duration)\s*[:=]?\s*(\d+)", low)
    out["max_seconds"] = float(m.group(1)) if m else 0
    m = re.search(r"(?:live|before|least|keep)[^.\n]{0,40}?(\d+) days", low)
    out["keep_days"] = int(m.group(1)) if m else 0
    for key, label in (("starts", "start date"), ("ends", "end date")):
        m = re.search(label + r"\s*\n+\s*(\d{1,2})/(\d{1,2})/(\d{4})", low)
        if m:
            out[key] = f"{m.group(3)}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"

    # Rules: a short title, then its explanation, separated by blank lines
    body = text[text.lower().find("clipper rules"):] if "clipper rules" in low else text[max(0, low.rfind("\nrules\n")):]
    blocks = [[x.strip() for x in b.splitlines() if x.strip()] for b in re.split(r"\n\s*\n", body)]
    rules = []
    for b in blocks:
        if b and re.search(r"clipper rules", b[0], re.I):
            b = b[1:]
        if b:
            rules.append((b[0].rstrip("."), " ".join(b[1:])))

    tags: dict = {}
    for m in re.finditer(r"(?<![\w.])@([\w.]{2,40})", text):
        tag = m.group(1).rstrip(".")
        if tag.lower() in {"everyone", "here"}:
            continue
        near = low[max(0, low.rfind("\n", 0, m.start())):(low.find("\n", m.end()) if low.find("\n", m.end()) > 0 else len(low))]
        for p, q in (("tiktok", "tiktok"), ("instagram", "instagram"), ("youtube", "youtube")):
            if q in near and p not in tags:
                tags[p] = "@" + tag
    out["tags"] = tags
    out["youtube_tag_in"] = "title" if re.search(r"youtube[^.\n]*title|title[^.\n]*youtube", low) else "description"

    found = [h for h in re.findall(r"#[A-Za-z]\w+", text)]
    out["disclosure"] = next((h for h in found if h.lower() in {"#ad", "#advertisement", "#sponsored"}), "")
    handled = set()
    credit = []
    for k, (title, more) in enumerate(rules):
        full = f"{title}. {more}".strip()
        t = full.lower()
        hit = False
        quoted = re.findall(r'"([^"]{3,120})"', full)
        if re.search(r"credit", full, re.I) and quoted and not credit:
            credit = quoted
            out.setdefault("must_include", []).extend(quoted)
            hit = True
        elif quoted and re.search(r"must|appear|clearly|include", t) and re.search(r"caption|on-screen", t):
            out.setdefault("must_include", []).extend(quoted)
            hit = True
        if re.match(r"mention .+ in every post", title, re.I):
            what = re.sub(r"^mention | in every post$", "", title, flags=re.I).strip()
            out.setdefault("must_include", []).append(what)
            hit = True
        if re.search(r"no other hashtags|only hashtag allowed", t):
            out["only_disclosure"] = hit = True
        if re.search(r"disclosure", title, re.I):
            hit = True
        if re.search(r"no split|split[- ]?screen", t) and _is_no(title):
            out["no_split"] = True
            hit = "only clip from" not in t
        if re.search(r"watermark", title, re.I) and _is_no(title):
            out["no_logo"] = True
        if re.search(r"both (speakers|people|hosts)", t):
            out["both_speakers"] = hit = True
        if re.search(r"misleading cuts|out of context|change what was said|misrepresent", t):
            out["keep_order"] = True
        if re.search(r"profanity|bleep|swear", t):
            out["bleep"] = True
        if re.search(r"no (reel )?covers?\b", t):
            out["no_cover"] = True
        if re.search(r"english (content )?only", t):
            out["english_only"] = hit = True
        if re.search(r"hook", title, re.I):
            out["hook_required"] = True
            hit = True
        if re.search(r"^tag @|minimum video length", title, re.I):
            hit = True
        if re.search(r"spell", title, re.I):
            hit = True
        if not hit and len(full) > 3 and not re.match(r"no need for", title, re.I) and k not in handled:
            out["checklist"].append(full)
    lines = []
    if credit:
        lines.append(". ".join(credit).rstrip(".") + ".")
    for q in out.get("must_include", []):
        if q.lower() not in " ".join(lines).lower():
            lines.append(q if credit or len(q) > 25 else f"From {q}")
    out["credit"] = "\n".join(lines)
    m = re.search(r"tone[^.\n]*?((?:curious|funny|serious|sharp|never)[^.\n]*)", text, re.I)
    m = re.search(r"\n([^\n]*(?:never gossipy|never mocking|curious and sharp|curious, sharp)[^\n]*)", text, re.I) or m
    out["tone"] = m.group(1).strip() if m else ""
    m = re.search(r"traffic tier\s*\n+\s*([^\n]+)", low)
    if m:
        out["checklist"].insert(0, f"Only views from this area count: {m.group(1).strip().replace('_', ' ')}.")
    m = re.search(r"at least ([\d,]+) views", low)
    if m and not any("view threshold" in q for q in out["checklist"]):
        out["checklist"].append(f"A post is paid only from {m.group(1)} views.")
    return _tidy_campaign(out)


@app.get("/api/campaigns")
def get_campaigns():
    return {"rows": sorted(load_campaigns().values(), key=lambda c: c["name"].lower()), "platforms": PLATFORMS}


class RulesText(BaseModel):
    text: str


@app.post("/api/campaigns/read")
def read_campaign_rules(req: RulesText):
    if len(req.text.strip()) < 40:
        raise HTTPException(400, "Paste the whole text of the campaign rules.")
    return read_rules(req.text[:60000])


@app.post("/api/campaigns")
def save_campaign(req: Campaign):
    row = _tidy_campaign(req.model_dump())
    with _CAMPAIGN_LOCK:
        rows = load_campaigns()
        if not re.fullmatch(r"[0-9a-z-]{4,40}", row["id"]):
            row["id"] = uuid.uuid4().hex[:10]
        rows[row["id"]] = row
        _save_json(CAMPAIGNS, rows)
    return row


@app.delete("/api/campaigns/{cid}")
def delete_campaign(cid: str):
    with _CAMPAIGN_LOCK:
        rows = load_campaigns()
        rows.pop(cid, None)
        _save_json(CAMPAIGNS, rows)
    return {"ok": True}


def campaign_of(J: dict) -> dict | None:
    """The campaign as it is now, or as it was when the clips were made if it has been deleted since."""
    kept = J.get("campaign")
    return (load_campaigns().get(kept["id"]) or kept) if kept else None


_SWEAR = re.compile(r"^(motherf|f+u+c+k|bullsh|sh[i1]t|bitch|assh|dick(?:head)?$|cunt|goddam|bastard|pussy|putain|merde|connard|salope|encul|mierda|puta|joder)", re.I)


def mask_swearing(words) -> int:
    """Captions show the first letter; the sound is bleeped wherever a word carries ***."""
    n = 0
    for w in words or []:
        bare = re.sub(r"^\W+", "", str(w["w"]))
        if _SWEAR.match(bare):
            tail = re.search(r"[.,!?;:…]*$", str(w["w"])).group(0)
            w["w"] = bare[0] + "***" + tail
            n += 1
    return n


# ---------------------------------------------------------------- posting
def post_texts(clip: dict, camp: dict | None) -> dict:
    """The text to paste on every platform, with what is still wrong with it."""
    c = camp or {}
    own = str(clip.get("post_text") or "").strip()
    hook = str(clip.get("top_text") or clip.get("title") or "").strip()
    out = {}
    for p in c.get("platforms") or PLATFORMS:
        tag = (c.get("tags") or {}).get(p, "")
        in_title = p == "youtube" and c.get("youtube_tag_in") == "title"
        say, credit = own, c.get("credit") or ""
        parts = [say]
        if credit:
            parts.append(credit + ("" if in_title or not tag or tag.lower() in say.lower() else f"\n{tag}"))
        elif tag and not in_title and tag.lower() not in say.lower():
            parts.append(tag)
        text = "\n\n".join(q for q in parts if q)
        if c.get("disclosure"):
            text += f"\n{c['disclosure']}"
        more = "" if c.get("only_disclosure") else (c.get("hashtags") if camp else "#shorts #reels #tiktok")
        if more:
            text += f"\n{more}"
        row = {"text": text, "title": ""}
        if p == "youtube":
            room = 100 - (len(tag) + 1 if in_title and tag else 0)
            title = hook if len(hook) <= room else hook[:room - 1].rsplit(" ", 1)[0] + "…"
            row["title"] = f"{title} {tag}".strip() if in_title else title
        row["problems"] = post_problems(clip, camp, p, row)
        out[p] = row
    return out


def _has(text: str, phrase: str) -> bool:
    flat = lambda t: re.sub(r"\s+", " ", t.replace("’", "'").replace("—", "-").replace("–", "-")).lower()
    return flat(phrase) in flat(text)


def post_problems(clip: dict, camp: dict | None, platform: str, row: dict) -> list[str]:
    own = str(clip.get("post_text") or "")
    if not own.strip():
        bad = ["Write one or two sentences about this clip."]
    elif camp and own.strip() == str(clip.get("post_draft") or "").strip():
        bad = ["This caption is still the AI's draft. Rewrite it in your own words."]
    else:
        bad = []
    if not camp:
        return bad
    shown = f"{row['title']} {row['text']} {clip.get('top_text') or ''}"
    for q in camp["must_include"]:
        if not _has(shown, q):
            bad.append(f"“{q}” is missing.")
    tag = camp["tags"].get(platform)
    if tag and tag.lower() not in (row["title"] if platform == "youtube" and camp["youtube_tag_in"] == "title" else row["text"]).lower():
        bad.append(f"The tag {tag} is missing.")
    marks = re.findall(r"#\w+", f"{row['title']} {row['text']}")
    if camp["only_disclosure"] and any(h.lower() != camp["disclosure"].lower() for h in marks):
        bad.append(f"Only {camp['disclosure'] or 'no hashtag'} is allowed: remove the other hashtags.")
    for w in camp["banned"]:
        if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", f"{own} {clip.get('top_text') or ''}", re.I):
            bad.append(f"“{w}” should not be used in this campaign.")
    return bad


def rule_problems(clip: dict, camp: dict | None) -> list[str]:
    """Campaign rules about the video itself."""
    if not camp:
        return []
    bad, sec = [], float(clip.get("duration") or 0)
    if camp["min_seconds"] and sec < camp["min_seconds"]:
        bad.append(f"Too short: {sec:.0f} s, and the minimum is {camp['min_seconds']:.0f} s.")
    if camp["max_seconds"] and sec > camp["max_seconds"]:
        bad.append(f"Too long: {sec:.0f} s, and the maximum is {camp['max_seconds']:.0f} s.")
    if camp["hook_required"] and not (clip.get("top_text") or "").strip():
        bad.append("This campaign asks for a hook text on the video.")
    if camp["keep_order"] and clip.get("opening") in {"loop", "strong"}:
        bad.append("This opening changes the order of what was said. The campaign forbids cuts that change the meaning, so “Starts normally” is safer.")
    if camp["both_speakers"] and clip.get("fit_mode") not in {None, "fit"}:
        bad.append("Both speakers must stay fully in the picture: check the framing.")
    if camp["no_split"] and clip.get("fit_mode") == "podcast_split":
        bad.append("Split screen is not allowed.")
    if camp["ends"] and time.strftime("%Y-%m-%d") > camp["ends"]:
        bad.append(f"This campaign ended on {camp['ends']}.")
    return bad


def draft_caption(clip: dict, words, job: str | None, camp: dict | None) -> str:
    """A first version of the caption. It is a draft: campaigns want your own words."""
    said = " ".join(clip_sentences(clip, words))[:1500] if words else ""
    if not said:
        return ""
    try:
        got = ollama_list(job, "You write the caption under a short video. One or two short sentences, under 160 characters, plain spoken English or the language of the "
                               "transcript. Say what the viewer will learn without giving the answer away. Only facts from the transcript. No hashtags, no emojis, no @. "
                               + (f"Tone: {camp['tone']} " if camp and camp["tone"] else "")
                               + (f"Never use these words: {', '.join(camp['banned'][:30])}. " if camp and camp["banned"] else "")
                               + 'Reply in JSON only: {"hooks":["..."]}', f"Transcript:\n{said}", "hooks", temperature=0.6)
        text = re.sub(r"\s+", " ", re.sub(r"[#@]\w+", "", got[0])).strip(" \"'") if got else ""
        return text[:240]
    except (OllamaUnavailable, ValueError) as exc:
        log(f"[POST] Caption draft skipped: {exc}")
        return ""


# ---------------------------------------------------------------- cover pictures
def make_covers(d: Path, i: int, files: list[Path], kw: dict, report: dict) -> list[str]:
    """The three best pictures of the clip, with the hook text placed clear of the face."""
    for old in d.glob(f"cover{i}_*.jpg"):
        _safe_delete_file(old)
    ranked = []
    for n, f in enumerate(files):
        img = cv2.imread(str(f))
        if img is None:
            continue
        h, w = img.shape[:2]
        small = cv2.resize(img, (360, max(2, round(h * 360 / w))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        light = float(gray[gray > 12].mean()) if (gray > 12).mean() > 0.1 else 0
        if light < 25:
            continue
        faces = find_faces(small)
        score = math.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()) / 2 - abs(light - 120) / 120
        boxes = []
        for o in faces:
            boxes.append((o["x"] / small.shape[1], o["y"] / small.shape[0], (o["x"] + o["w"]) / small.shape[1], (o["y"] + o["h"]) / small.shape[0]))
        if faces:
            o = max(faces, key=lambda q: q["w"] * q["h"])
            x0, y0, x1, y1 = (int(max(0, v)) for v in (o["x"], o["y"], o["x"] + o["w"], o["y"] + o["h"]))
            face = gray[y0:max(y0 + 2, y1), x0:max(x0 + 2, x1)]
            turned = abs(o["eyes_mid"] - (o["x"] + o["w"] / 2)) / o["w"] if "eyes_mid" in o else 0
            inside = o["x"] >= 0 and o["x"] + o["w"] <= small.shape[1]
            score += 1.5 + 2 * o["score"] + min(1.5, o["w"] / 90) + math.log1p(cv2.Laplacian(face, cv2.CV_32F).var()) / 3 - 3 * turned - (0 if inside else 2)
        ranked.append((score, n, f, boxes))
    ranked.sort(key=lambda q: -q[0])
    chosen: list = []
    for q in ranked:
        if all(abs(q[1] - o[1]) >= 2 for o in chosen):
            chosen.append(q)
        if len(chosen) == 3:
            break
    urls = []
    for k, (_, _, f, boxes) in enumerate(chosen):
        w, h = report["out"]
        style = {q: kw[q] for q in ("top_text_color", "top_bg_enabled", "top_bg_color", "top_bg_opacity") if q in kw}
        size = min(180.0, float(kw.get("top_text_scale_pct", 100)) * 1.35)
        best = None
        for y in (16, 20, 24, 62, 68, 74):
            box = text_boxes({"top_text": kw.get("top_text"), "top_y_pct": y, "top_text_scale_pct": size}, None, w, h).get("hook")
            if not box:
                break
            over = sum(max(0, min(q[2], box[2]) - max(q[0], box[0])) * max(0, min(q[3], box[3]) - max(q[1], box[1])) for q in boxes)
            if best is None or over < best[0] - 1e-4:
                best = (over, y)
        texts, temp = build_top_text_filters(kw.get("top_text") or "", w, h, d, i, 50.0, best[1] if best else 16, size, **style)
        chain = [q for q in (filter_chain(kw.get("clip_filter")), *texts) if q]
        out = d / f"cover{i}_{k}.jpg"
        try:
            run(["ffmpeg", "-y", "-i", str(f.resolve()), "-vf", ",".join(chain) or "null", "-frames:v", "1", "-q:v", "2", str(out.resolve())], cwd=d)
            urls.append(f"/files/{d.name}/{out.name}")
        finally:
            for t in temp:
                _safe_delete_file(t)
    return urls


def add_covers(clip: dict, d: Path, i: int, kw: dict, report: dict) -> None:
    files = sorted(d.glob(f"still{i}_*.jpg"))
    try:
        clip["covers"] = make_covers(d, i, files, kw, report) if files else []
        clip["cover"] = min(int(clip.get("cover") or 0), max(0, len(clip["covers"]) - 1))
    except Exception as exc:
        log(f"[COVER] No cover for clip {i + 1}: {exc}")
        clip["covers"] = []
    finally:
        for f in files:
            _safe_delete_file(f)


# ---------------------------------------------------------------- storage: one copy of every video, jobs that survive a restart
SOURCES = DATA / "_sources"
SOURCES.mkdir(exist_ok=True)
SETTINGS = DATA / "_settings.json"
_STORE_LOCK = threading.RLock()


def source_key(path: Path) -> str:
    """Same video, same key: size plus three samples of its content."""
    size, h = path.stat().st_size, hashlib.sha1()
    h.update(str(size).encode())
    with open(path, "rb") as f:
        for at in {0, max(0, size // 2), max(0, size - (4 << 20))}:
            f.seek(at)
            h.update(f.read(4 << 20))
    return h.hexdigest()[:12]


def keep_source(path: Path) -> Path:
    """Move a video into the shared folder, or drop it when the same one is already there."""
    with _STORE_LOCK:
        key = source_key(path)
        target = next(SOURCES.glob(f"{key}.*"), None)
        if target is None:
            target = SOURCES / f"{key}{path.suffix.lower() or '.mp4'}"
            try:
                path.replace(target)
            except OSError:
                shutil.move(str(path), str(target))
        elif path.resolve() != target.resolve():
            _safe_delete_file(path)
        os.utime(target)
        return target


def src_path(job: str, meta: dict) -> Path:
    p = DATA / meta["src"] if meta.get("src") else DATA / job / meta["src_name"]
    if not p.is_file():
        raise HTTPException(410, "The original video was deleted to free space, so this clip can be watched and downloaded but no longer changed.")
    return p


def save_job(job: str) -> None:
    J = JOBS.get(job)
    if not J or J.get("status") != "Done" or not (DATA / job).is_dir():
        return
    keep = {k: v for k, v in J.items() if k not in {"_eta", "_ai", "_ai_all", "_cancelled", "learning"}}
    try:
        _save_json(DATA / job / "job.json", keep)
    except Exception as exc:
        log(f"[JOB {job}] Could not be saved for later: {exc}")


def load_jobs() -> None:
    for f in DATA.glob("*/job.json"):
        try:
            J = json.loads(f.read_text(encoding="utf-8"))
            for c in J.get("clips") or []:
                if c.get("edit"):
                    c["edit"]["text"] = {int(k): v for k, v in c["edit"]["text"].items()}
            JOBS[f.parent.name] = J
        except Exception as exc:
            log(f"[STORE] {f} could not be read: {exc}")


def storage_limit() -> float:
    try:
        return float(json.loads(SETTINGS.read_text(encoding="utf-8"))["limit_gb"])
    except Exception:
        return 10.0


def _busy_sources() -> set[str]:
    return {Path(J["_src"]).name for J in JOBS.values() if J.get("_src") and J.get("status") not in {"Done", "Failed", "Cancelled"}}


def _originals() -> list[Path]:
    """Copies of the original videos, oldest use first. Older versions of the studio kept them next to the clips."""
    busy = _busy_sources()
    running = {j for j, J in JOBS.items() if J.get("status") not in {"Done", "Failed", "Cancelled"}}
    rows = [f for f in SOURCES.iterdir() if f.is_file() and f.name not in busy]
    rows += [f for f in DATA.glob("*/source.*") if not f.parent.name.startswith("_") and f.parent.name not in running]
    return sorted(rows, key=lambda f: f.stat().st_mtime)


def storage_view() -> dict:
    total = originals = 0
    for f in DATA.rglob("*"):
        try:
            if f.is_file() and "_models" not in f.parts:
                size = f.stat().st_size
                total += size
                if f.parent == SOURCES or f.name.startswith("source."):
                    originals += size
        except OSError:
            pass
    return {"total": total, "originals": originals, "clips": total - originals, "limit_gb": storage_limit()}


def free_space(everything: bool = False) -> int:
    """Delete original videos, oldest first, until the studio fits in its limit. Clips are never touched here."""
    freed = 0
    with _STORE_LOCK:
        over = storage_view()["total"] - storage_limit() * 1e9
        for f in _originals():
            if not everything and over - freed <= 0:
                break
            try:
                size = f.stat().st_size
                f.unlink()
                freed += size
            except OSError as exc:
                log(f"[STORE] {f.name} could not be deleted: {exc}")
    if freed:
        log(f"[STORE] {freed / 1e6:.0f} MB of original videos deleted")
    return freed


class StorageRequest(BaseModel):
    limit_gb: float


@app.get("/api/storage")
def get_storage():
    return storage_view()


@app.post("/api/storage")
def set_storage(req: StorageRequest):
    if not 1 <= req.limit_gb <= 2000:
        raise HTTPException(400, "Choose a limit between 1 and 2000 GB.")
    _save_json(SETTINGS, {"limit_gb": req.limit_gb})
    freed = free_space()
    return {**storage_view(), "freed": freed}


@app.post("/api/storage/clean")
def clean_storage():
    freed = free_space(everything=True)
    return {**storage_view(), "freed": freed}


# ---------------------------------------------------------------- the queue: one video at a time
_QUEUE: "queue.Queue[tuple]" = queue.Queue()


def _worker():
    while True:
        job, args = _QUEUE.get()
        J = JOBS.get(job)
        try:
            if J and not J.get("_cancelled"):
                work(job, *args)
                save_job(job)
                free_space()
        except Exception as exc:
            log(f"[QUEUE] {job}: {exc}")
            if J:
                J.update(status="Failed", detail="Processing failed", error=str(exc))
        finally:
            shutil.rmtree(TMP_JOBS_DIR / job, ignore_errors=True)
            _QUEUE.task_done()


def brief(job: str, J: dict) -> dict:
    eta = J.get("_eta")
    live = eta and J["status"] not in {"Queued", "Done", "Failed", "Cancelled"}
    return {"id": job, "name": J.get("name") or "Video", "status": J["status"], "progress": eta.percent() if live else J.get("progress", 0),
            "error": J.get("error") or "", "clips": len(J.get("clips") or []) if J["status"] == "Done" else 0}


@app.get("/api/batch")
def batch_view(id: str = ""):
    """All videos added together. Without an id: the batch being worked on now, if any."""
    if not id:
        id = next((J.get("batch") or "" for J in JOBS.values() if J["status"] not in {"Done", "Failed", "Cancelled"}), "")
    rows = [brief(j, J) for j, J in JOBS.items() if id and J.get("batch") == id]
    return {"id": id, "rows": rows}


def video_name(J: dict) -> str:
    return re.sub(r"\.(mp4|mov|mkv|webm|avi|m4v)$", "", J.get("name") or "Video", flags=re.I)


def public_job(job: str, J: dict) -> dict:
    camp = campaign_of(J)
    meta = J.get("_meta") or {}
    try:
        editable = bool(src_path(job, meta))
    except (HTTPException, KeyError):
        editable = False
    return {"id": job, "name": video_name(J), "made": J.get("made"), "batch": J.get("batch"),
            "campaign": {q: camp[q] for q in ("id", "name", "keep_days", "ends", "no_cover", "checklist")} if camp else None,
            "clips": [{**public_clip(c), "editable": editable, "post": post_texts(c, camp), "rules": rule_problems(c, camp)} for c in J.get("clips") or []]}


@app.get("/api/library")
def library():
    rows = [public_job(j, J) for j, J in list(JOBS.items()) if J.get("status") == "Done"]
    newest: dict = {}
    for r in rows:
        newest[r["batch"]] = max(newest.get(r["batch"], 0), r["made"] or 0)
    return {"rows": sorted(rows, key=lambda r: (-newest[r["batch"]], r["made"] or 0))}


def _find_clip(job: str, idx: int) -> tuple[dict, dict]:
    J = JOBS.get(job) or {}
    clip = next((c for c in J.get("clips") or [] if c.get("index") == idx), None)
    if clip is None:
        raise HTTPException(404, "This clip does not exist any more.")
    return J, clip


class PostRequest(BaseModel):
    text: str | None = None
    cover: int | None = None
    posted: dict[str, bool] | None = None


@app.post("/api/jobs/{job}/clips/{clip_idx}/post")
def set_post(job: str, clip_idx: int, req: PostRequest):
    J, clip = _find_clip(job, clip_idx)
    if req.text is not None:
        clip["post_text"] = req.text.strip()[:1500]
    if req.cover is not None and 0 <= req.cover < len(clip.get("covers") or []):
        clip["cover"] = req.cover
    for p, on in (req.posted or {}).items():
        if p in PLATFORMS:
            rows = clip.setdefault("posted", {})
            if on:
                rows.setdefault(p, time.time())
            else:
                rows.pop(p, None)
    save_job(job)
    return next(c for c in public_job(job, J)["clips"] if c["index"] == clip_idx)


@app.delete("/api/jobs/{job}")
def delete_job(job: str):
    J = JOBS.get(job)
    if not J or not re.fullmatch(r"[0-9a-f]{8}", job):
        raise HTTPException(404, "This video is not in the list any more.")
    if J["status"] not in {"Done", "Failed", "Cancelled"}:
        raise HTTPException(400, "This video is still being processed. Cancel it first.")
    JOBS.pop(job)
    shutil.rmtree(DATA / job, ignore_errors=True)
    return {"ok": True}


class KitItem(BaseModel):
    job: str
    index: int
    file: str | None = None


class KitRequest(BaseModel):
    items: list[KitItem]
    kit: bool = True


def safe_name(text: str, most: int = 60) -> str:
    return re.sub(r"\s+", " ", re.sub(r'[<>:"/\\|?*\x00-\x1f#%&]', " ", text or "")).strip(" .")[:most].strip(" .") or "Clip"


@app.post("/api/kit")
def download_kit(req: KitRequest):
    """A folder per video. With kit: a folder per clip holding the video, its cover and the text for every platform."""
    out = DATA / f"kit_{uuid.uuid4().hex[:8]}.zip"
    names: dict[str, str] = {}
    used: set[str] = set()
    added = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED) as zf:
        for it in req.items[:400]:
            J, clip = _find_clip(it.job, it.index)
            mp4, _ = _resolve_clip_mp4(it.job, DATA / it.job, clip, it.index, f"/files/{it.job}/{it.file}" if it.file else None)
            if mp4 is None:
                continue
            if it.job not in names:
                base = name = safe_name(video_name(J))
                n = 2
                while name.lower() in used:
                    name, n = f"{base} ({n})", n + 1
                used.add(name.lower())
                names[it.job] = name
            title = f"{it.index + 1} - {safe_name(clip.get('top_text') or clip.get('title') or 'Clip', 50)}"
            m = re.search(r"_v(\d)\.mp4$", mp4.name)
            title += f" V{m.group(1)}" if m else ""
            if not req.kit:
                zf.write(mp4, f"{names[it.job]}/{title}.mp4")
            else:
                folder = f"{names[it.job]}/{title}"
                zf.write(mp4, f"{folder}/video.mp4")
                covers = clip.get("covers") or []
                if covers:
                    pic = DATA / it.job / Path(covers[min(int(clip.get("cover") or 0), len(covers) - 1)]).name
                    if pic.is_file():
                        zf.write(pic, f"{folder}/cover.jpg")
                for p, row in post_texts(clip, campaign_of(J)).items():
                    body = (f"TITLE\n{row['title']}\n\nDESCRIPTION\n" if row["title"] else "") + row["text"]
                    if row["problems"]:
                        body = "NOT READY YET:\n- " + "\n- ".join(row["problems"]) + "\n\n----------\n\n" + body
                    zf.writestr(f"{folder}/{PLATFORMS[p]}.txt", body.replace("\n", "\r\n").encode("utf-8-sig"))
            added += 1
    if not added:
        _safe_delete_file(out)
        raise HTTPException(404, "No clip to download.")
    return FileResponse(out.resolve(), media_type="application/zip", filename="rodwell-clips.zip", background=BackgroundTask(_safe_delete_file, out))


# ---------------------------------------------------------------- hooks and scores
_STRONG = re.compile(
    r"\b(why|how|secrets?|never|nobody|no one|stop|mistakes?|worst|wrong|truth|lie[sd]?|million|billion|money|crazy|insane|"
    r"impossible|shocking|dangerous|illegal|but|instead|unless|pourquoi|comment|jamais|personne|arr[êe]te[zr]?|erreurs?|"
    r"pire|v[ée]rit[ée]|mensonges?|argent|fou|folle|incroyable|impossible|dangereux|mais|sauf|porqu[ée]|nunca|nadie|verdad|error|dinero|pero)\b", re.I)
_SLOW = re.compile(
    r"^\W*(so|okay|ok|well|alright|hello|hi|hey|welcome|today|thanks|thank you|bonjour|bonsoir|salut|bienvenue|alors|donc|"
    r"bon|voil[àa]|aujourd'hui|merci|hola|bienvenidos|bueno|hoy|gracias)\b", re.I)


def hook_strength(text: str) -> int:
    """How strongly the first words pull a viewer in, from -20 to +20. A guide, not a view prediction."""
    opening = " ".join(str(text or "").split()[:14])
    if not opening:
        return 0
    pts = min(12, 6 * len({m.lower() for m in _STRONG.findall(opening)}))
    pts += 6 if "?" in opening else 0
    pts += 4 if re.search(r"\d", opening) else 0
    pts -= 14 if _SLOW.search(opening) else 0
    pts -= 4 * min(2, sum(1 for w in opening.lower().split() if w.strip(",.") in FILLERS))
    return max(-20, min(20, pts))


def clip_sentences(clip: dict, words) -> list[str]:
    out, cur = [], []
    for w in words or []:
        if float(w["e"]) <= float(clip["start"]) or float(w["s"]) >= float(clip["end"]) or _tok(w) in FILLERS:
            continue
        cur.append(str(w["w"]).strip())
        if cur[-1].endswith((".", "!", "?")):
            out.append(" ".join(cur))
            cur = []
    return out + ([" ".join(cur)] if cur else [])


_VAGUE = re.compile(r"(on the line|you need to (hear|know|see)|nobody (talks|tells|warns)|this (part|moment|one|changes|is why|will)|changes? everything|what happens next|"
                    r"^the (truth|secret|answer|real reason)\b|the (truth|secret|answer)\W*$|game.?changer|mind.?blow|you won't believe|think again|revolution\W*$|the future\W*$|is it worth it|what's at stake)", re.I)


def video_topic(job: str | None) -> str:
    """The name of the video, when it says something. File names such as IMG_2031 do not."""
    name = re.sub(r"[_\-|]+", " ", video_name(JOBS.get(job or "", {})) if job in JOBS else "")
    name = re.sub(r"\s+", " ", re.sub(r"\(\d+\)|\b(final|copy|export|1080p|720p|4k|edit(ed)?|clip|video)\b", " ", name, flags=re.I)).strip()
    plain = [w for w in re.findall(r"[^\W\d_]{2,}", name)]
    return name if len(plain) >= 3 and not re.match(r"^(img|vid|dsc|mov|screen)\b", name, re.I) else ""


def _roots(text: str) -> set[str]:
    """Word beginnings, so wildfire and wildfires count as the same subject."""
    return {w[:6] if len(w) > 6 else w.rstrip("s") for w in _content(text)}


def hook_quality(hook: str, topic: str, said: str) -> float:
    """Better when it names what the clip is about, stays short and is not one of the empty phrases everybody uses."""
    mine, main = _roots(hook), _roots(topic)
    count: dict[str, int] = {}
    for w in re.findall(r"[\w']+", said.lower()):
        for q in _roots(w):
            count[q] = count.get(q, 0) + 1
    often = {q for q, n in count.items() if n >= 3}
    n = len(hook.split())
    points = 4 * min(2, len(mine & main)) + 2 * min(2, len((mine & often) - main)) + min(1, len(mine & set(count)))
    points += hook_strength(hook) / 5 + (1.5 if hook.endswith("?") else 0)
    points -= 7 if _VAGUE.search(hook) else 0
    points -= 0 if mine & (main | often) else 2 if mine & set(count) else 6
    points -= 2 * max(0, 4 - n) + 1.5 * max(0, n - 11)
    # A number that was never said would be a false claim
    points -= 9 if _numbers(hook) - _numbers(f"{topic} {said}") else 0
    return points


_NOT = re.compile(r"\b(not|no|never|none|nope|nobody|nothing|without|cannot|\w+n't|ne|pas|jamais|rien|aucune?|nunca|nada|nadie|sin)\b", re.I)
_POINTS_AWAY = re.compile(r"^\W*(it|it's|that|that's|this|these|those|they|they're|he|he's|she|she's|then|and|but|so|which|i'd|you're|c'est|ça|cela|il|elle|ils|elles|eso|esto|ellos?)\b", re.I)
HOOK_FROM = ("mix", "said", "question")
HOOK_LINES_SHAPE = {"type": "object", "required": ["hooks"], "properties": {"hooks": {"type": "array", "items": {
    "type": "object", "required": ["line", "fact", "hook"], "properties": {"line": {"type": "integer"}, "fact": {"type": "string"}, "hook": {"type": "string"}}}}}}
# Two solved examples teach a small model the voice much better than rules do
HOOK_EXAMPLES = [
    {"role": "user", "content": "Name of the video: Why Airports Struggle With Snow\n1. So how bad does it get?\n2. I mean they lose, like, two million a day when it snows.\n3. Yeah.\n"
                                "4. And the crazy thing is the plows are sitting there, nobody is trained to drive them.\n5. Denver is the only one that trains people all year."},
    {"role": "assistant", "content": json.dumps({"hooks": [
        {"line": 4, "fact": "Airports have snow plows but nobody is trained to drive them", "hook": "Airports own snow plows. Nobody can drive them."},
        {"line": 2, "fact": "Airports lose two million dollars on a snow day", "hook": "One snow day costs an airport $2 million?!"},
        {"line": 4, "fact": "The snow plows are not used because of missing training", "hook": "So the airport's snow plows just... sit there?"},
        {"line": 5, "fact": "Denver is the only airport that trains drivers all year", "hook": "Only one airport is actually ready for snow"},
        {"line": 2, "fact": "Snow is very expensive for airports", "hook": "Now I get why airports are terrified of snow"}]})},
    {"role": "user", "content": "Name of the video: Was the Bridge Collapse Preventable\n1. The inspectors wrote it down in March, the bridge is not safe.\n2. That is in the report?\n"
                                "3. It's in the report. But the report went to one office and the people who close roads sit in another office.\n4. You need rest, honestly, after reading it."},
    {"role": "assistant", "content": json.dumps({"hooks": [
        {"line": 1, "fact": "Inspectors wrote in March that the bridge was not safe", "hook": "Inspectors said the bridge wasn't safe. In March."},
        {"line": 3, "fact": "The report never reached the people who close roads", "hook": "The bridge warning went to the wrong office"},
        {"line": 1, "fact": "The danger was known before the collapse", "hook": "The bridge was reported unsafe before it fell"},
        {"line": 3, "fact": "The warning and the decision were in two different offices", "hook": "How does a bridge warning get lost between offices?"},
        {"line": 4, "fact": "The report is hard to read", "hook": "Reading this bridge report is genuinely hard"}]})},
]
CHECKS_SHAPE = {"type": "object", "required": ["checks"], "properties": {"checks": {"type": "array", "items": {
    "type": "object", "required": ["n", "said", "verdict"], "properties": {
        "n": {"type": "integer"}, "said": {"type": "string"}, "verdict": {"type": "string", "enum": ["true", "opposite", "not said"]}}}}}}


def tidy_hook(raw: str) -> str:
    """Cleaned, never cut in the middle: a shortened quote can say something else."""
    txt = re.sub(r"\s+", " ", re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", str(raw or "").strip())).strip(" \"“”'`.,;:-")
    return txt[:1].upper() + txt[1:]


def _numbers(text: str) -> set[str]:
    names = {"two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
             "deux": "2", "trois": "3", "quatre": "4", "cinq": "5", "sept": "7", "huit": "8", "neuf": "9", "dix": "10",
             "dos": "2", "tres": "3", "cuatro": "4", "cinco": "5", "seis": "6", "siete": "7", "ocho": "8", "nueve": "9", "diez": "10"}
    text = re.sub(r"\bdecades?\b", "10", text, flags=re.I)
    return {names.get(t, t) for t in re.findall(r"\d+|\b(?:" + "|".join(names) + r")\b", text.lower())}


# Words that make a claim bigger than it was
_LOUD = {"heavy", "huge", "massive", "clearly", "always", "every", "everyone", "everybody", "nobody", "never", "only", "worst", "best", "biggest", "deadly", "deadliest", "hate", "hates", "love", "loves",
         "shocking", "secret", "secretly", "lie", "lied", "lies", "refuse", "refused", "ignore", "ignored", "blame", "fault", "kill", "kills", "killed", "destroy", "destroys", "impossible", "illegal", "proof", "proven", "guaranteed"}


def hook_backed(hook: str, kind: str, near: str, said: str, topic: str) -> bool:
    """Do the words of the hook really come from the clip? near = the sentence it is made from and its neighbours."""
    mine = _roots(hook)
    if not mine or not _numbers(hook) <= _numbers(f"{said} {topic}"):
        return False
    known, heard = _roots(f"{said} {topic}"), set(re.findall(r"[\w']+", f"{said} {topic}".lower()))
    if {w for w in re.findall(r"[\w']+", hook.lower()) if w in _LOUD} - heard:
        return False
    if not mine & (_roots(near) | _roots(topic)) or len(mine & known) < 0.34 * len(mine):
        return False
    # "Nobody listened" when nobody said so is an accusation, not a hook
    return kind == "question" or not _NOT.search(re.sub(r"\b(can't|don't|isn't|wasn't) (you|we|they|it)\b", "", hook, flags=re.I)) or bool(_NOT.search(near))


def hook_rank(row: dict, topic: str, said: str) -> float:
    """Clear, about the subject, and as close as possible to what is heard."""
    hook = row["text"]
    mine, source = _roots(hook), _roots(row.get("from") or "")
    # Everyday words that nobody said are fine: that is how a person reacts
    points = 0.6 * hook_quality(hook, topic, said) - 0.6 * len(mine - _roots(f"{said} {topic}")) + 3 * len(mine & source) / max(1, len(mine)) + 0.8 * min(6, len(mine))
    points += 4 if re.search(r"[.?!…]\s+\S|\b[A-Z]{3,}\b.*[a-z]|\?!|\.\.\.", hook) else 0
    points += 1.5 if re.search(r"\b(gonna|just|so|wait|actually|nope|turns out|even|really|\w+'(s|re|t|ve|ll))\b", hook, re.I) else 0
    points += max(0, 2.5 - row.get("place", 3)) - (2 if re.search(r", (making|which|because|so that)\b", hook, re.I) else 0)
    points -= 3 if re.match(r"(how|what|who|when) (do|does|did|is|are|was|were|can)\b", hook, re.I) or re.match(r"(is|was|were|are|did|does|do) (the|a|an)\b", hook, re.I) else 0
    points -= 4 if _POINTS_AWAY.search(hook) else 1.5 if re.match(r"(I|I'm|I've|we|my|je|yo)\b", hook, re.I) else 0
    points -= 1.5 if re.search(r"\b(it|they|them|those|that|this|he|she)\b", hook, re.I) else 0
    points -= 1.5 if row.get("echo") else 0
    return points - (3 if len(hook) > 60 else 0)


def heard_hooks(lines: list[str], topic: str, said: str) -> list[dict]:
    """Whole sentences of the clip, short and clear enough to be a hook exactly as they were said."""
    rows = []
    for line in lines:
        hook = tidy_hook(line)
        if 4 <= len(hook.split()) <= 12 and len(hook) <= 64 and not _POINTS_AWAY.search(hook) and not _SLOW.search(hook) and len(_roots(hook)) >= 2:
            rows.append({"text": hook, "from": line, "kind": "question" if hook.endswith("?") else "said"})
    return rows


def hook_ideas(clip: dict, words, style: str, job: str | None, source: str = "mix", fresh: bool = False) -> list[dict]:
    """Hooks that come from the clip, best first: {"text", "from", "kind"}. "from" is the sentence that proves it.
    The AI must point at a sentence, the words are compared with the speech, then the AI checks every hook once more."""
    camp = campaign_of(JOBS.get(job or "", {})) or {}
    lines, topic = clip_sentences(clip, words), video_topic(job)
    while len(" ".join(lines)) > 2600:
        lines.pop()
    said = " ".join(lines)
    if not said:
        return []
    blocked = lambda h: any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", h, re.I) for w in camp.get("banned") or [])
    only = {"said": " Every hook is a statement, no questions.", "question": " Every hook is a question."}.get(source, "")
    tone = {"podcast": " Sharp, about the business side.", "gaming": " Energetic, like a gamer.", "story": " Emotional, like telling a story."}.get(style, "")
    raw = ollama_list(
        job,
        "You run a popular short video page. You just watched a clip and write the text on screen that makes people stop scrolling.\n"
        "For each idea: line = number of the sentence, fact = what the speaker means there, in plain words with the real names, "
        "hook = that fact the way you would text it to a friend: spoken, a little reaction, 5 to 11 words.\n"
        "The hook says the same as the fact. Name the subject so a stranger gets it. No new facts or numbers, never the opposite, no accusation the speaker does not make. "
        "If people got hurt, stay serious. Skip small talk. No emojis, no hashtags. Same language as the clip. Give 5 ideas, the most surprising first."
        + only + tone + (f" Tone asked by the client: {camp['tone']} Never mocking, never misleading." if camp.get("tone") else "")
        + (f" Never use these words: {', '.join(camp['banned'][:30])}." if camp.get("banned") else ""),
        (f"Name of the video: {topic}\n" if topic else "") + "\n".join(f"{n}. {x}" for n, x in enumerate(lines, 1)) + "\n(Write fact and hook in the same language as these sentences.)",
        "hooks", temperature=0.8 if fresh else 0.6, shape=HOOK_LINES_SHAPE, examples=HOOK_EXAMPLES)
    rows: list[dict] = []
    for x in raw:
        hook = tidy_hook(x.get("hook") or "")
        kind = "question" if hook.endswith("?") else "said"
        if not 3 <= len(hook.split()) <= 13 or len(hook) > 68 or blocked(hook) or source not in ("mix", kind) or hook.lower() in {q["text"].lower() for q in rows}:
            continue
        # The sentence it is made from: the one whose words fit best, not only the number the AI gave
        given, copied = int(x.get("line") or 0) - 1, _roots(str(x.get("fact") or "")) | _roots(hook)
        k = max(range(len(lines)), key=lambda n: len(copied & _roots(lines[n])) + (1.5 if n == given else 0))
        if hook_backed(hook, kind, " ".join(lines[max(0, k - 1):k + 2]), said, topic):
            rows.append({"text": hook, "from": lines[k], "kind": kind, "place": len(rows)})
        else:
            log(f"[HOOK] Not in the clip: {hook}")
    if not rows:
        return []
    try:
        checks = ollama_list(
            job,
            'You are a strict fact checker. You get the transcript of a clip and hooks written for it. The hooks are written like a friend talks: surprise, humour and feelings are allowed. The facts must be right. '
            'For every hook, first write in "said" what the transcript really says about that point, in a few words, then give the verdict.\n'
            '"true": the fact behind the hook is in the transcript with the same meaning.\n'
            '"opposite": the transcript says the contrary, or the hook mixes up who or what is better, worse, right or wrong.\n'
            '"not said": the hook adds a fact or accuses somebody of something the transcript does not say, or is about something the clip does not talk about.\n'
            'When in doubt, do not answer "true".',
            (f"Name of the video: {topic}\n" if topic else "") + "Transcript:\n" + "\n".join(lines) + "\n\nHooks:\n" + "\n".join(f"{n}. {x['text']}" for n, x in enumerate(rows, 1)),
            "checks", temperature=0.0, shape=CHECKS_SHAPE)
        verdict = {int(c.get("n") or 0): c for c in checks}
        kept = []
        for n, x in enumerate(rows, 1):
            c = verdict.get(n) or {}
            if c.get("verdict") == "true":
                # Repeating the hook instead of the speech is a weaker check
                x["echo"] = tidy_hook(c.get("said") or "").lower().rstrip("?") == x["text"].lower().rstrip("?")
                kept.append(x)
            else:
                log(f"[HOOK] Thrown out ({c.get('verdict') or 'not checked'}): {x['text']}")
        rows = kept
    except ValueError as exc:
        log(f"[HOOK] The second check gave no answer ({exc}); only hooks made of words that are heard are kept.")
        rows = [x for x in rows if x["kind"] == "said" and _roots(x["text"]) <= _roots(f"{said} {topic}")]
    return sorted(rows, key=lambda x: -hook_rank(x, topic, said))


def make_hooks(clip: dict, words, count: int, style: str, job: str | None, source: str = "mix") -> list[str]:
    """The best checked hooks, each about something different. Only when the AI has none, twice: a sentence of the clip as it was said, or the name of the video."""
    camp = campaign_of(JOBS.get(job or "", {})) or {}
    allowed = lambda h: not any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", h, re.I) for w in camp.get("banned") or [])
    lines, topic = clip_sentences(clip, words), video_topic(job)
    said, rows = " ".join(lines), []
    try:
        rows = hook_ideas(clip, words, style, job, source) or hook_ideas(clip, words, style, job, "mix", fresh=True)
    except (OllamaUnavailable, ValueError) as exc:
        notice(job, f"The AI could not write hooks, so sentences from the clip were used as they were said: {exc}")
    spare = sorted((x for x in heard_hooks(lines, topic, said) if allowed(x["text"])), key=lambda x: -hook_rank(x, topic, said))
    if not rows:
        rows = spare
    if not rows and topic and allowed(topic) and len(topic) <= 64:
        rows.append({"text": tidy_hook(topic), "from": "", "kind": "name"})
    chosen: list[dict] = []
    for strict in (True, False):
        for x in rows:
            near = any(len(_roots(x["text"]) & _roots(y["text"])) > 0.6 * max(1, min(len(_roots(x["text"])), len(_roots(y["text"])))) for y in chosen)
            if len(chosen) < count and x["text"].lower() not in {y["text"].lower() for y in chosen} and not (strict and near):
                chosen.append(x)
    clip["hook_src"] = {x["text"]: x["from"] for x in chosen if x["from"]}
    return [x["text"] for x in chosen]


def _format_transcript_for_ollama(words, max_chars: int = 400000) -> str:
    if not words:
        return ""
    lines: list[str] = []
    chunk: list[str] = []
    chunk_start = float(words[0].get("s", 0.0))
    chunk_end = chunk_start
    for w in words:
        txt = str(w.get("w", "")).strip()
        if not txt:
            continue
        if not chunk:
            chunk_start = float(w.get("s", 0.0))
        chunk.append(txt)
        chunk_end = float(w.get("e", chunk_start))
        if (chunk_end - chunk_start >= 6.0) or txt.endswith((".", "!", "?")):
            lines.append(f"[{chunk_start:.1f}-{chunk_end:.1f}] {' '.join(chunk)}")
            chunk = []
    if chunk:
        lines.append(f"[{chunk_start:.1f}-{chunk_end:.1f}] {' '.join(chunk)}")
    joined = "\n".join(lines)
    return joined[:max_chars]


def choose_moments(candidates: list[dict], limit: int, duration: float, spread: bool, key: str) -> list[dict]:
    """The best moments that do not overlap. With spread on, every part of the video gets its turn before a part gets a second one."""
    best = sorted(candidates, key=lambda c: (-c[key], c["start"]))
    picked: list[dict] = []

    def free(c: dict) -> bool:
        return all(max(0.0, min(c["end"], p["end"]) - max(c["start"], p["start"])) / max(0.1, min(c["end"] - c["start"], p["end"] - p["start"])) <= 0.25 for p in picked)

    if spread and limit > 1 and best and duration > 0:
        zones, floor = min(limit, 12), best[0][key] - 30
        for z in range(zones):
            # A weak part is skipped: its place goes to the next best moment of the whole video
            here = (c for c in best if int(min(zones - 1, (c["start"] + c["end"]) / 2 / duration * zones)) == z and c[key] >= floor and free(c))
            if found := next(here, None):
                picked.append(found)
    for c in best:
        if len(picked) >= limit:
            break
        if free(c):
            picked.append(c)
    return picked


def pick_moments_ollama(
    src: Path,
    duration: float,
    words,
    clip_duration: int,
    max_clips: int,
    loop_cut: bool = False,
    src_w: int = 1920,
    src_h: int = 1080,
    job: str | None = None,
):
    limit = max(1, min(int(max_clips), 30))
    target = max(5, min(int(clip_duration), 300))
    min_len = max(4.0, round(target * 0.65, 1))
    max_len = min(float(duration), round(target * 1.35, 1))
    if 20 <= target <= 30:
        min_len, max_len = 20.0, min(float(duration), 30.0)

    if not words or duration <= 0:
        notice(job, "There is no speech to read, so clips were chosen by sound and movement instead of AI.")
        return pick_best_moments_local(
            src=src,
            duration=duration,
            words=words,
            clip_duration=target,
            max_clips=limit,
            src_w=src_w,
            src_h=src_h,
            job=job,
        )

    chunks, cur = [], ""
    for line in _format_transcript_for_ollama(words).split("\n"):
        if cur and len(cur) + len(line) > 6000:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    # Each part is asked for about twice its share. More would not fit in one answer
    per_part = min(limit, 10, max(3, math.ceil(2 * limit / len(chunks))))
    loop_instruction = (
        "LOOP RULE: Prefer moments whose final sentence connects naturally back into the opening line "
        "so viewers barely notice the video restarted. Avoid clips ending on sign-offs like 'thank you' or 'that's why'."
        if loop_cut
        else "Start right on a strong hook sentence with zero fluff and end right after the payoff or complete thought."
    )

    system = (
        "You are a senior short-form video editor (TikTok, Reels, Shorts). "
        f"Pick up to {per_part} highest-retention moments from the timestamped transcript. "
        f"Each clip MUST be {min_len}s to {max_len}s long (target ~{target}s), open on a complete sentence "
        f"that stands alone without earlier context, and finish the thought. {loop_instruction} "
        "The first sentence must be the most striking one: a bold claim, contradiction or open question, never a greeting or warm-up. "
        "End on the payoff line itself, with no thanks, recap or call to subscribe. "
        "Reply in JSON only, writing title, hook and why in the transcript's language: "
        '{"clips":[{"start":12.4,"end":28.0,"title":"Short title","score":88,"hook":"On-screen hook, max 8 words","why":"One sentence"}]}'
    )
    try:
        arr, last_problem = [], ""
        for n_chunk, chunk in enumerate(chunks):
            check_cancelled(job)
            if n_chunk == 0:
                eta_of(job).plan("ai", len(chunks), job_model(job))
            eta_of(job).done("ai", n_chunk)
            if job in JOBS:
                JOBS[job]["detail"] = f"{job_model(job)} is reading part {n_chunk + 1} of {len(chunks)}..."
            try:
                arr += ollama_list(job, system, f"Video duration: {duration:.1f}s\nTranscript:\n{chunk}", "clips")
            except ValueError as exc:
                last_problem = str(exc)
            except OllamaUnavailable:
                if not arr:
                    raise
                break
        eta_of(job).done("ai", len(chunks))
        check_cancelled(job)
        if not arr:
            raise ValueError(last_problem or "no usable answer")
        n_secs = int(math.ceil(duration))
        signals = [
            (0.5, compute_speech_hook_scores(words, n_secs)),
            (0.3, compute_local_audio_energy(src, n_secs, job=job)),
            (0.2, compute_local_visual_motion(src, n_secs, src_w, src_h, job=job)),
        ]

        candidates: list[dict] = []
        for idx, item in enumerate(arr):
            if not isinstance(item, dict):
                continue
            try:
                raw_s = float(item.get("start", 0.0))
                raw_e = float(item.get("end", raw_s + target))
            except (TypeError, ValueError):
                continue
            if raw_e <= raw_s or raw_s >= duration:
                continue
            # Small models often ignore the length rule, so hold them to it
            if raw_e - raw_s < min_len:
                raw_e = min(duration, raw_s + target)
                raw_s = max(0.0, min(raw_s, raw_e - min_len))
            raw_e = min(raw_e, raw_s + max_len)
            s_snap, e_snap = _snap_to_word_boundaries(raw_s, raw_e, words, duration)
            if e_snap - s_snap < 3.0:
                continue
            raw_score = item.get("score", 78)
            try:
                score_val = max(30, min(99, int(round(float(raw_score)))))
            except (TypeError, ValueError):
                score_val = 78
            local, total = 0.0, 0.0
            for weight, sig in signals:
                part = list(sig)[int(s_snap):int(math.ceil(e_snap))]
                if part:
                    local += weight * float(sum(part)) / len(part)
                    total += weight
            if total:
                score_val = int(round(0.75 * score_val + 25 * max(0.0, min(1.0, local / total))))
            candidates.append(
                {
                    "start": s_snap,
                    "end": e_snap,
                    "title": _clean_single_hook(str(item.get("title") or "")),
                    "score": score_val,
                    "hook": _clean_single_hook(str(item.get("hook") or "")),
                    "why": str(item.get("why") or "Selected by local Ollama LLM.").strip(),
                }
            )

        model = learn()
        for cand in candidates:
            said = " ".join(str(w["w"]) for w in words if float(w["e"]) > cand["start"] and float(w["s"]) < cand["end"])
            own = audience_score(model, {"title": cand["hook"], "first": said, "said": said, "seconds": cand["end"] - cand["start"]})
            cand["_rank"] = cand["score"] if own is None else 0.5 * cand["score"] + 0.5 * own
        picked = choose_moments(candidates, limit, duration, bool(JOBS.get(job or "", {}).get("_spread", True)), "_rank")

        if not picked:
            raise ValueError("No valid non-overlapping clips parsed from Ollama output.")

        picked.sort(key=lambda c: c["start"])
        log(f"[OLLAMA MOMENTS] Selected {len(picked)} clip(s) using {job_model(job)}.")
        return picked
    except JobCancelledError:
        raise
    except Exception as exc:
        notice(job, f"The AI could not choose the clips, so they were chosen by sound, movement and speech: {exc}")
        return pick_best_moments_local(
            src=src,
            duration=duration,
            words=words,
            clip_duration=target,
            max_clips=limit,
            src_w=src_w,
            src_h=src_h,
            job=job,
        )


def is_cancelled(job: str | None) -> bool:
    if not job or job not in JOBS:
        return False
    return bool(JOBS[job].get("_cancelled"))


def check_cancelled(job: str | None):
    if is_cancelled(job):
        raise JobCancelledError("Job cancelled by user.")


def register_proc(job: str | None, proc: subprocess.Popen):
    if not job:
        return
    with _PROC_LOCK:
        _ACTIVE_PROCS.setdefault(job, set()).add(proc)


def unregister_proc(job: str | None, proc: subprocess.Popen):
    if not job:
        return
    with _PROC_LOCK:
        s = _ACTIVE_PROCS.get(job)
        if s:
            s.discard(proc)


def terminate_job_procs(job: str):
    with _PROC_LOCK:
        procs = list(_ACTIVE_PROCS.get(job) or [])
        _ACTIVE_PROCS[job] = set()
    for p in procs:
        try:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    p.kill()
        except Exception:
            pass


def cleanup_job_dir(job: str):
    for d in (DATA / job, TMP_JOBS_DIR / job):
        try:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        except Exception as e:
            log(f"[JOB {job}] Cleanup warning: {e}")


def run(cmd, cwd=None, job: str | None = None):
    check_cancelled(job)
    out = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, cwd=cwd)
    register_proc(job, proc)
    try:
        while proc.poll() is None:
            if is_cancelled(job):
                try:
                    proc.terminate()
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
                raise JobCancelledError("Process stopped due to job cancellation.")
            time.sleep(0.15)
        check_cancelled(job)
        if proc.returncode:
            out.seek(0, os.SEEK_END)
            out.seek(max(0, out.tell() - 600))
            err_tail = out.read().decode(errors="ignore")
            raise RuntimeError(f"{cmd[0]} failed: {err_tail}")
    finally:
        out.close()
        unregister_proc(job, proc)


def find_font_file() -> str:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return ""


def get_video_info(src: Path) -> tuple[float, int, int]:
    r = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:stream_side_data=rotation:stream_tags=rotate:format=duration",
            "-of",
            "json",
            str(src.resolve()),
        ],
        capture_output=True,
        text=True,
    )
    if r.returncode or not r.stdout.strip():
        raise RuntimeError("Could not inspect video metadata with ffprobe.")
    info = json.loads(r.stdout)
    duration = float(info.get("format", {}).get("duration") or 0.0)
    streams = info.get("streams") or []
    w = int(streams[0].get("width") or 1920) if streams else 1920
    h = int(streams[0].get("height") or 1080) if streams else 1080
    if streams:
        rot = (streams[0].get("tags") or {}).get("rotate") or 0
        for side in streams[0].get("side_data_list") or []:
            rot = side.get("rotation", rot)
        if int(abs(float(rot))) % 180 == 90:
            w, h = h, w
    return duration, w, h


def has_audio(src: Path) -> bool:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=index",
                        "-of", "csv=p=0", str(src.resolve())], capture_output=True, text=True)
    return bool(r.stdout.strip())


def extract_wav_16k_mono(src: Path, out_wav: Path, job: str | None = None) -> Path:
    run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(src.resolve()),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(out_wav.resolve()),
        ],
        job=job,
    )
    return out_wav


def ingest(d: Path, url: str, job: str | None = None) -> Path:
    if url:
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "-f",
            "bv*[height<=1080]+ba/b[height<=1080]",
            "--merge-output-format",
            "mp4",
            "--print-to-file",
            "title",
            str(d / "title.txt"),
        ]
        cookies_file = DATA / "cookies.txt"
        if cookies_file.exists():
            cmd.extend(["--cookies", str(cookies_file.resolve())])
        cmd.extend(["-o", str(d / "source.%(ext)s"), url])
        run(cmd, job=job)
    return next(d.glob("source.*"))


def get_whisper_model(model_name: str):
    from faster_whisper import WhisperModel

    threads = max(1, int(os.getenv("WHISPER_THREADS", str(min(6, os.cpu_count() or 4)))))
    with _WHISPER_LOCK:
        if model_name not in _WHISPER_CACHE:
            built_in = Path(f"/opt/whisper-{model_name}")
            _WHISPER_CACHE[model_name] = WhisperModel(
                str(built_in) if built_in.exists() else model_name,
                device="cpu",
                compute_type="int8",
                cpu_threads=threads,
            )
        return _WHISPER_CACHE[model_name]


# ---------------------------------------------------------------- precise speech model (English)
SPEECH_DIR = DATA / "_models" / "speech"
SPEECH_URL = os.getenv("SPEECH_URL", "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2")
SPEECH_SHA = "6fc4426b54aa549a0019b8a75b8dea59164e71790a37ac56a045ad57f915f714"
SPEECH_FILES = ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt")
SPEECH_BYTES = 482_440_461
_SPEECH: dict = {"state": "", "percent": 0, "error": ""}
_SPEECH_LOCK = threading.Lock()


def speech_ready() -> bool:
    return (SPEECH_DIR / "ready").is_file() and all((SPEECH_DIR / f).is_file() for f in SPEECH_FILES)


def speech_view() -> dict:
    return {**_SPEECH, "ready": speech_ready()}


def install_speech() -> None:
    """Download the model and the program that runs it into the data folder. A stopped download goes on where it was."""
    part = SPEECH_DIR / "model.tar.bz2.part"
    try:
        SPEECH_DIR.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(SPEECH_DIR).free < 1.6e9:
            raise RuntimeError("There is not enough free space. 1.6 GB is needed during the installation.")
        _SPEECH.update(state="Downloading", percent=0, error="")
        for attempt in range(8):
            have = part.stat().st_size if part.exists() else 0
            if have >= SPEECH_BYTES:
                break
            try:
                ask = urllib.request.Request(SPEECH_URL, headers={"Range": f"bytes={have}-", "User-Agent": "rodwell-clips"})
                with urllib.request.urlopen(ask, timeout=60) as res, part.open("ab" if have and res.status == 206 else "wb") as out:
                    done = have if have and res.status == 206 else 0
                    while chunk := res.read(1 << 20):
                        out.write(chunk)
                        done += len(chunk)
                        _SPEECH["percent"] = min(99, int(100 * done / SPEECH_BYTES))
            except OSError as exc:
                log(f"[SPEECH] The download stopped ({exc}); trying again.")
                if attempt == 7:
                    raise RuntimeError("The download stopped too many times. Press the button again to go on from here.") from exc
                time.sleep(3)
        _SPEECH.update(state="Installing", percent=99)
        digest = hashlib.sha256()
        with part.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
        if digest.hexdigest() != SPEECH_SHA:
            _safe_delete_file(part)
            raise RuntimeError("The downloaded file is damaged. Press the button again.")
        with tarfile.open(part, "r:bz2") as tar:
            for m in tar:
                name = Path(m.name).name
                if m.isfile() and name in SPEECH_FILES:
                    with tar.extractfile(m) as a, (SPEECH_DIR / name).open("wb") as b:
                        shutil.copyfileobj(a, b, 1 << 20)
        got = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--upgrade", "--target", str(SPEECH_DIR / "lib"), "sherpa-onnx==2.0.4", "sherpa-onnx-core==2.0.4"],
                             capture_output=True, text=True)
        if got.returncode:
            raise RuntimeError("The speech program could not be installed: " + (got.stderr.strip().splitlines() or ["unknown error"])[-1][:200])
        pieces = [x.rsplit(" ", 1)[0] for x in (SPEECH_DIR / "tokens.txt").read_text(encoding="utf-8").splitlines()]
        (SPEECH_DIR / "bpe.vocab").write_text("".join(f"{p}\t{-i}\n" for i, p in enumerate(pieces) if p != "<blk>"), encoding="utf-8")
        speech_model()
        (SPEECH_DIR / "ready").touch()
        _safe_delete_file(part)
        _SPEECH.update(state="", percent=100)
        log("[SPEECH] The precise model is ready.")
    except Exception as exc:
        log(f"[SPEECH] Installation failed: {exc}")
        _SPEECH.update(state="", error=str(exc)[:300])


def speech_model(names: bool = False):
    """Loaded for one video and released after it, so the memory is free for the language model."""
    lib = str((SPEECH_DIR / "lib").resolve())
    if lib not in sys.path:
        sys.path.append(lib)
    import sherpa_onnx

    at = lambda f: str(SPEECH_DIR / f)
    listen = {"decoding_method": "modified_beam_search", "max_active_paths": 4, "modeling_unit": "bpe", "bpe_vocab": at("bpe.vocab"), "hotwords_score": 3.0} if names else {}
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=at(SPEECH_FILES[0]), decoder=at(SPEECH_FILES[1]), joiner=at(SPEECH_FILES[2]), tokens=at(SPEECH_FILES[3]),
        num_threads=max(1, min(6, os.cpu_count() or 4)), model_type="nemo_transducer", **listen)


def expected_names(job: str | None) -> list[str]:
    """Names the speech model should listen for: those typed by the user and those in the name of the campaign."""
    J = JOBS.get(job or "", {})
    names = [x.strip() for x in str(J.get("_names") or "").split(",")]
    title = str((campaign_of(J) or {}).get("name") or "")
    names += [w for w in re.findall(r"[^\W\d_][\w'-]{3,}", title) if w[0].isupper() and w.lower() not in {"other", "people's", "business", "campaign", "with", "from", "official", "clipping", "podcast", "clips"}]
    out = []
    for w in names:
        w = re.sub(r"[^\w' -]", "", w)[:40].strip()
        if len(w) >= 3 and w.lower() not in {x.lower() for x in out}:
            out.append(w)
    return out[:20]


def _hear(model, sound, rate: int, names: list[str], on_progress=None, job: str | None = None) -> list[dict]:
    words: list[dict] = []
    a = 0
    while a < len(sound):
        check_cancelled(job)
        b = len(sound)
        if b - a > 30 * rate:
            # Cut long sound in the quietest moment, so no word is split
            lo, step = a + 20 * rate, rate // 10
            part = sound[lo:a + 29 * rate]
            loud = np.convolve((part[:len(part) // step * step].reshape(-1, step) ** 2).mean(axis=1), np.ones(3) / 3, mode="same")
            b = lo + int(loud[1:-1].argmin() + 1) * step + step // 2
        stream = model.create_stream(hotwords="/".join(names)) if names else model.create_stream()
        stream.accept_waveform(rate, np.concatenate([sound[a:b], np.zeros(rate // 4, np.float32)]))
        model.decode_stream(stream)
        got, t0 = stream.result, a / rate
        spans = list(got.durations) if len(got.durations) == len(got.tokens) else [0.08] * len(got.tokens)
        first = True
        for piece, at, long in zip(got.tokens, got.timestamps, spans):
            text, s0 = piece.strip(" \u2581"), t0 + float(at)
            if first or piece[:1] in " \u2581" or (text[:1] == "$" and words[-1]["w"][-1:] not in "($"):
                words.append({"s": s0, "e": s0 + max(0.08, float(long)), "w": text})
            else:
                words[-1]["w"] += text
                if re.search(r"\w", text):
                    words[-1]["e"] = s0 + max(0.08, float(long))
            first = False
        a = b
        if on_progress:
            on_progress(b / rate)
    return [w for w in words if re.search(r"\w", w["w"])]


def fix_names(words: list[dict], heard: list[dict], names: list[str]) -> list[dict]:
    """Put an expected name where the first pass wrote something that only sounds like it."""
    parts = {_tok({"w": p}) for n in names for p in n.split()}
    for h in heard:
        name = _tok(h)
        if name not in parts:
            continue
        near = [k for k, w in enumerate(words) if w["e"] > h["s"] + 0.05 and w["s"] < h["e"] - 0.05]
        around = words[max(0, near[0] - 1):near[-1] + 2] if near else []
        if not near or len(near) > 3 or any(name in _tok(w) for w in around):
            continue
        a, b = words[near[0]], words[near[-1]]
        # Only when it is about as long: otherwise other words would be lost
        if b["e"] - a["s"] > h["e"] - h["s"] + 0.5:
            continue
        tail = re.search(r"[.,!?]*$", b["w"]).group(0)
        words[near[0]:near[-1] + 1] = [{"s": a["s"], "e": b["e"], "w": re.sub(r"[.,!?]+$", "", h["w"]) + tail}]
    return words


def precise_words(wav: Path, names: list[str], on_progress=None, job: str | None = None) -> list[dict]:
    import wave

    with wave.open(str(wav), "rb") as f:
        rate = f.getframerate()
        sound = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    share = 0.45 if names else 1.0
    words = _hear(speech_model(), sound, rate, [], on_progress and (lambda t: on_progress(t * share)), job)
    if names and words:
        words = fix_names(words, _hear(speech_model(True), sound, rate, names, on_progress and (lambda t: on_progress(len(sound) / rate * share + t * (1 - share))), job), names)
    for w, after in zip(words, words[1:] + [{"s": len(sound) / rate}]):
        w["e"] = round(max(w["s"] + 0.06, min(w["e"], after["s"])), 3)
        w["s"] = round(w["s"], 3)
    return words


def transcribe(
    src: Path,
    on_detail=None,
    on_progress=None,
    job: str | None = None,
    language: str = "auto",
    vad_filter: bool = False,
):
    check_cancelled(job)
    model_name = JOBS.get(job or "", {}).get("_whisper") or os.getenv("WHISPER_MODEL", "small")
    wav_dir = TMP_JOBS_DIR / (job or "misc")
    wav_dir.mkdir(parents=True, exist_ok=True)
    wav_path = wav_dir / "audio_16k.wav"

    msg0 = "Extracting 16kHz mono audio to RAM/tmp..."
    log(f"[WHISPER] {msg0}")
    if on_detail:
        on_detail(msg0)
    extract_wav_16k_mono(src, wav_path, job=job)
    check_cancelled(job)

    if model_name == "precise":
        try:
            if not speech_ready():
                raise RuntimeError("it is not installed yet")
            lang = language if language and language != "auto" else ""
            if not lang:
                if on_detail:
                    on_detail("Checking the language...")
                from faster_whisper.audio import decode_audio

                lang = get_whisper_model("small").detect_language(decode_audio(str(wav_path))[:30 * 16000])[0]
            if lang == "en":
                names = expected_names(job)
                if on_detail:
                    on_detail("Loading the precise speech model...")
                words = precise_words(wav_path, names, on_progress, job)
                log(f"[SPEECH] {len(words)} words. Names expected: {', '.join(names) or 'none'}")
                return words
            notice(job, "The precise speech model only understands English, so Small was used for this video.")
        except JobCancelledError:
            raise
        except Exception as exc:
            notice(job, f"The precise speech model could not be used ({str(exc)[:160]}), so Small was used.")
        model_name = "small"

    msg1 = f"Loading Whisper model ({model_name})..."
    log(f"[WHISPER] {msg1}")
    if on_detail:
        on_detail(msg1)
    model = get_whisper_model(model_name)
    check_cancelled(job)

    lang_arg = None if (not language or language == "auto") else language.strip()
    msg2 = f"Transcribing audio (lang={lang_arg or 'auto'}, vad={vad_filter})..."
    log(f"[WHISPER] {msg2}")
    if on_detail:
        on_detail(msg2)

    segs, _ = model.transcribe(
        str(wav_path),
        language=lang_arg,
        beam_size=3,
        word_timestamps=True,
        vad_filter=bool(vad_filter),
        condition_on_previous_text=False,
    )
    words = []
    if on_progress:
        on_progress(0)
    for sg in segs:
        check_cancelled(job)
        if on_progress:
            on_progress(float(getattr(sg, "end", 0) or 0))
        if sg.words:
            for w in sg.words:
                if words and re.match(r"[-,.%'’]\S*", w.word):
                    # "70" + ",000" and "co" + "-tenancy" are one word on the screen
                    words[-1].update(w=words[-1]["w"] + w.word.strip(), e=float(w.end))
                elif w.word.strip():
                    words.append({"s": float(w.start), "e": float(w.end), "w": w.word.strip()})
    log(f"[WHISPER] Transcription complete ({len(words)} words).")
    return words


def build_fixed_clips(end: float, clip_duration: int, max_clips: int, reason: str):
    step = max(3, min(int(clip_duration), 300))
    limit = max(1, min(int(max_clips), 30))
    clips = [
        {
            "start": float(t),
            "end": float(min(t + step, end)),
            "title": "",
            "score": 50,
            "why": reason,
        }
        for n, t in enumerate(range(0, int(end), step))
        if end - t > min(2, step * 0.3)
    ][:limit]
    if not clips and end > 0:
        clips = [
            {
                "start": 0.0,
                "end": float(min(float(step), end)),
                "title": "Clip 1",
                "score": 50,
                "why": reason,
            }
        ]
    return clips


def _normalize_01(arr):
    if np is None or arr is None or len(arr) == 0:
        return []
    a = np.asarray(arr, dtype=np.float64)
    a = np.nan_to_num(a, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(a, 5))
    hi = float(np.percentile(a, 95))
    if hi - lo < 1e-9:
        mx = float(np.max(a))
        if mx < 1e-9:
            return [0.0] * len(a)
        return [max(0.0, min(1.0, float(v) / mx)) for v in a]
    return [max(0.0, min(1.0, (float(v) - lo) / (hi - lo))) for v in a]


def compute_local_audio_energy(src: Path, n_secs: int, job: str | None = None) -> list[float]:
    if np is None or n_secs <= 0:
        return [0.5] * max(1, n_secs)

    wav_path = TMP_JOBS_DIR / (job or "misc") / "audio_16k.wav"
    if not wav_path.exists():
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            extract_wav_16k_mono(src, wav_path, job=job)
        except Exception as exc:
            log(f"[MOMENTS] Audio extraction for energy skipped: {exc}")
            return [0.5] * n_secs

    try:
        raw = wav_path.read_bytes()
        if len(raw) <= 44:
            return [0.0] * n_secs
        pcm = np.frombuffer(raw[44:], dtype=np.int16).astype(np.float32) / 32768.0
        sr = 16000
        energies = []
        for s in range(n_secs):
            chunk = pcm[s * sr : (s + 1) * sr]
            if len(chunk) == 0:
                energies.append(0.0)
            else:
                rms = float(np.sqrt(np.mean(chunk * chunk)))
                energies.append(rms)
        return _normalize_01(energies)
    except Exception as exc:
        log(f"[MOMENTS] Audio energy fallback: {exc}")
        return [0.5] * n_secs


def compute_local_visual_motion(
    src: Path,
    n_secs: int,
    src_w: int = 1920,
    src_h: int = 1080,
    job: str | None = None,
) -> list[float]:
    if np is None or n_secs <= 0:
        return [0.5] * max(1, n_secs)

    check_cancelled(job)
    gw = 256
    gh = max(2, round((max(1, src_h) * (gw / max(1, src_w))) / 2) * 2)
    frame_bytes = gw * gh

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(src.resolve()),
        "-vf",
        f"fps=1,scale={gw}:{gh}:flags=fast_bilinear,format=gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    register_proc(job, proc)
    try:
        sec_motion = []
        prev_frame = None
        while len(sec_motion) < n_secs:
            if is_cancelled(job):
                proc.terminate()
                raise JobCancelledError("Cancelled during motion analysis.")
            buf = proc.stdout.read(frame_bytes) if proc.stdout else b""
            if not buf or len(buf) < frame_bytes:
                break
            cur = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
            if prev_frame is None:
                sec_motion.append(0.0)
            else:
                sec_motion.append(float(np.mean(np.abs(cur - prev_frame))) / 255.0)
            prev_frame = cur

        proc.wait(timeout=5)
        if not sec_motion:
            return [0.5] * n_secs
        while len(sec_motion) < n_secs:
            sec_motion.append(sec_motion[-1])
        return _normalize_01(sec_motion[:n_secs])
    except JobCancelledError:
        raise
    except Exception as exc:
        log(f"[MOMENTS] Visual motion fallback: {exc}")
        return [0.5] * n_secs
    finally:
        unregister_proc(job, proc)


def compute_speech_hook_scores(words, n_secs: int) -> list[float]:
    if n_secs <= 0:
        return [0.0]
    if not words:
        return [0.0] * n_secs

    per_sec_counts = [0.0] * n_secs
    hook_boost_secs = [0.0] * n_secs
    hook_starters = {
        "why", "how", "what", "when", "where", "who", "watch", "look",
        "crazy", "insane", "secret", "never", "stop", "wait", "best",
        "pourquoi", "comment", "regarde", "incroyable", "jamais", "secret",
    }

    for idx, w in enumerate(words):
        t = float(w.get("s", 0.0))
        sec_i = max(0, min(n_secs - 1, int(t)))
        per_sec_counts[sec_i] += 1.0
        tok = re.sub(r"[^a-zA-Zà-ÿÀ-Ÿ0-9]", "", str(w.get("w", ""))).lower()
        if tok in hook_starters or (idx > 0 and str(words[idx - 1].get("w", "")).endswith(("?", "!"))):
            hook_boost_secs[sec_i] += 0.45

    norm_density = _normalize_01(per_sec_counts)
    norm_hooks = _normalize_01(hook_boost_secs)
    return [min(1.0, 0.65 * norm_density[i] + 0.35 * norm_hooks[i]) for i in range(n_secs)]


def pick_best_moments_local(
    src: Path,
    duration: float,
    words,
    clip_duration: int,
    max_clips: int,
    src_w: int = 1920,
    src_h: int = 1080,
    job: str | None = None,
):
    step = max(3, min(int(clip_duration), 300))
    limit = max(1, min(int(max_clips), 30))
    if duration <= 0:
        return build_fixed_clips(0.0, step, limit, "Short or empty video.")

    n_secs = max(1, int(math.ceil(duration)))
    audio_arr = compute_local_audio_energy(src, n_secs, job=job)
    motion_arr = compute_local_visual_motion(src, n_secs, src_w=src_w, src_h=src_h, job=job)
    speech_arr = compute_speech_hook_scores(words, n_secs)

    w_audio = 0.45
    w_motion = 0.35
    w_speech = 0.20 if words else 0.0
    total_w = w_audio + w_motion + w_speech

    win_len = min(float(step), duration)
    stride = max(1.0, min(float(step) / 3.0, 5.0))
    candidates = []

    t = 0.0
    max_start = max(0.0, duration - win_len)
    while t <= max_start + 1e-6:
        check_cancelled(job)
        s = round(min(t, max_start), 2)
        e = round(min(duration, s + win_len), 2)
        i0 = max(0, min(n_secs - 1, int(math.floor(s))))
        i1 = max(i0 + 1, min(n_secs, int(math.ceil(e))))

        a_mean = float(sum(audio_arr[i0:i1]) / max(1, i1 - i0))
        m_mean = float(sum(motion_arr[i0:i1]) / max(1, i1 - i0))
        sp_mean = float(sum(speech_arr[i0:i1]) / max(1, i1 - i0))

        raw_score = (w_audio * a_mean + w_motion * m_mean + w_speech * sp_mean) / total_w
        score = int(max(15, min(99, round(25 + raw_score * 74))))

        reasons = []
        if a_mean >= 0.62:
            reasons.append("high audio energy")
        if m_mean >= 0.62:
            reasons.append("strong visual motion")
        if words and sp_mean >= 0.55:
            reasons.append("active speech / hook")
        if not reasons:
            reasons.append("local activity peak")

        candidates.append(
            {
                "start": float(s),
                "end": float(e),
                "score": score,
                "why": "Local peak: " + ", ".join(reasons),
            }
        )
        if max_start <= 1e-6:
            break
        t += stride

    picked = choose_moments(candidates, limit, duration, bool(JOBS.get(job or "", {}).get("_spread", True)), "score")

    if not picked:
        return build_fixed_clips(duration, step, limit, "Fallback fixed window.")

    if words:
        for p in picked:
            p["start"], p["end"] = _snap_to_word_boundaries(p["start"], p["end"], words, duration)
    picked.sort(key=lambda item: item["start"])
    return [
        {
            "start": p["start"],
            "end": p["end"],
            "title": "",
            "score": p["score"],
            "why": p["why"],
        }
        for idx, p in enumerate(picked)
    ]


def pick_moments(
    words,
    clip_duration: int = 15,
    max_clips: int = 5,
    duration_fallback: float = 0.0,
    moment_mode: str = "ollama",
    loop_cut: bool = False,
    src: Path | None = None,
    src_w: int = 1920,
    src_h: int = 1080,
    job: str | None = None,
):
    step = max(3, min(int(clip_duration), 300))
    limit = max(1, min(int(max_clips), 30))

    if moment_mode == "whole" and duration_fallback > 0:
        return [{"start": 0.0, "end": duration_fallback, "title": "", "score": 65, "hook": "", "why": "The whole video, with pauses removed."}]

    if moment_mode == "ollama" and src is not None and duration_fallback > 0:
        return pick_moments_ollama(
            src=src,
            duration=duration_fallback,
            words=words,
            clip_duration=step,
            max_clips=limit,
            loop_cut=loop_cut,
            src_w=src_w,
            src_h=src_h,
            job=job,
        )

    if moment_mode == "smart_local" and src is not None and duration_fallback > 0:
        return pick_best_moments_local(
            src=src,
            duration=duration_fallback,
            words=words,
            clip_duration=step,
            max_clips=limit,
            src_w=src_w,
            src_h=src_h,
            job=job,
        )

    if words is None:
        return build_fixed_clips(
            duration_fallback, step, limit, f"Fixed {step}s window (transcription disabled)."
        )

    if not words:
        raise RuntimeError("No speech detected in this video.")

    clips = build_fixed_clips(words[-1]["e"], step, limit, f"Fixed {step}s window.")
    for c in clips:
        c["start"], c["end"] = _snap_to_word_boundaries(c["start"], c["end"], words, duration_fallback or c["end"])
    return clips


def resolve_clip_top_text(
    clip: dict,
    clip_idx: int,
    top_text_mode: str,
    shared_top_text: str,
    custom_texts: list[str],
) -> str:
    mode = (top_text_mode or "auto").strip()
    if mode == "none":
        return ""
    if mode == "same":
        return (shared_top_text or "").strip()
    if mode == "custom":
        if clip_idx < len(custom_texts) and (custom_texts[clip_idx] or "").strip():
            return custom_texts[clip_idx].strip()
        return (shared_top_text or "").strip()
    title = (clip.get("title") or "").strip()
    if title:
        return title
    return (shared_top_text or "").strip()


def compute_output_size(aspect_ratio: str, resolution: str, src_w: int, src_h: int) -> tuple[int, int]:
    if aspect_ratio in ASPECT_RATIOS:
        rw, rh, base_w, base_h = ASPECT_RATIOS[aspect_ratio]
        if resolution in RES_LONG_EDGE:
            # Networks expect 1080 px on the short side: 1080x1350, 1080x1080...
            scale = RES_LONG_EDGE[resolution] / 1920
            out_w = max(2, round(base_w * scale / 2) * 2)
            out_h = max(2, round(base_h * scale / 2) * 2)
        else:
            if rw < rh:
                out_h = src_h if resolution == "original" else base_h
                out_w = max(2, round(out_h * rw / rh / 2) * 2)
            else:
                out_w = src_w if resolution == "original" else base_w
                out_h = max(2, round(out_w * rh / rw / 2) * 2)
        return out_w, out_h

    if resolution in RES_LONG_EDGE and max(src_w, src_h) > 0:
        long_edge = RES_LONG_EDGE[resolution]
        scale = long_edge / max(src_w, src_h)
        out_w = max(2, round(src_w * scale / 2) * 2)
        out_h = max(2, round(src_h * scale / 2) * 2)
        return out_w, out_h

    even_w = max(2, src_w - (src_w % 2))
    even_h = max(2, src_h - (src_h % 2))
    return even_w, even_h


def _clean_ass_word(w: str) -> str:
    txt = (w or "").replace("\\", "").replace("{", "").replace("}", "").strip()
    return re.sub(r"\s+", " ", txt)


def ass(
    ws,
    play_res_x: int = 1080,
    play_res_y: int = 1920,
    has_logo: bool = False,
    caption_x_pct: float = 50.0,
    caption_y_pct: float = 73.0,
    caption_scale_pct: float = 100.0,
    caption_color: str = "#FFFFFF",
    caption_highlight_color: str = "#FACC15",
    caption_bg_enabled: bool = True,
    caption_bg_color: str = "#000000",
    caption_bg_opacity: float = 0.65,
    paced_emphasis: bool = True,
):
    ts = lambda x: f"{int(max(0.0, x) // 3600)}:{int(max(0.0, x) % 3600 // 60):02d}:{max(0.0, x) % 60:05.2f}"
    scale_mult = max(0.6, min(1.8, float(caption_scale_pct) / 100.0))
    font_size = max(24, round(66 * (play_res_y / 1920) * scale_mult))

    cx = round(play_res_x * (max(5.0, min(95.0, float(caption_x_pct))) / 100.0))
    cy = round(play_res_y * (max(5.0, min(95.0, float(caption_y_pct))) / 100.0))

    primary_col = _hex_to_ass_bgr(caption_highlight_color, 1.0)
    secondary_col = _hex_to_ass_bgr(caption_color, 1.0)
    outline_col = _hex_to_ass_bgr(caption_bg_color, caption_bg_opacity) if caption_bg_enabled else "&H00050505"
    back_col = _hex_to_ass_bgr(caption_bg_color, caption_bg_opacity) if caption_bg_enabled else "&H80050505"
    border_style = 3 if caption_bg_enabled else 1
    outline_w = 12 if caption_bg_enabled else 5
    shadow_w = 0 if caption_bg_enabled else 2

    out = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {play_res_x}\n"
        f"PlayResY: {play_res_y}\n"
        "WrapStyle: 0\n"
        "[V4+ Styles]\n"
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,"
        "Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding\n"
        f"Style: D,Arial,{font_size},{primary_col},{secondary_col},{outline_col},{back_col},-1,0,0,0,100,100,0,0,{border_style},{outline_w},{shadow_w},5,40,40,20,1\n"
        "[Events]\n"
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text\n"
    )

    clean_ws = []
    for w in ws or []:
        cw = _clean_ass_word(w.get("w", ""))
        if not cw:
            continue
        s = float(w.get("s", 0.0))
        e = float(w.get("e", s + 0.2))
        if e <= s:
            e = s + 0.2
        clean_ws.append({"s": s, "e": e, "w": cw})

    group_size = 2 if paced_emphasis else 3
    group_count = 0
    for i in range(0, len(clean_ws), group_size):
        g = clean_ws[i : i + group_size]
        parts = []
        for item in g:
            dur_cs = max(1, min(500, int(round((item["e"] - item["s"]) * 100))))
            parts.append(f"{{\\k{dur_cs}}}{item['w'].upper()}")
        start_t = max(0.0, g[0]["s"])
        end_t = max(start_t + 0.15, g[-1]["e"])
        out += f"Dialogue: 0,{ts(start_t)},{ts(end_t)},D,,0,0,0,,{{\\an5\\pos({cx},{cy})}}{' '.join(parts)}\n"
        group_count += 1

    return out, group_count


def escape_ff_expr(expr: str) -> str:
    return expr.replace(",", "\\,")


def build_top_text_filters(
    text: str,
    out_w: int,
    out_h: int,
    work_dir: Path,
    clip_idx: int,
    top_x_pct: float | None = None,
    top_y_pct: float | None = None,
    top_text_scale_pct: float = 100.0,
    top_text_color: str = "#FFFFFF",
    top_bg_enabled: bool = True,
    top_bg_color: str = "#000000",
    top_bg_opacity: float = 0.70,
    font_file: str | None = None,
) -> tuple[list[str], list[Path]]:
    clean = re.sub(r"\s+", " ", (text or "")).strip()
    if not clean:
        return [], []

    resolved_font = font_file if font_file is not None else find_font_file()
    font_opt = f"fontfile={resolved_font}:" if resolved_font else ""

    base_font = 52
    if len(clean) > 28:
        base_font = 44
    if len(clean) > 50:
        base_font = 38
    scale_mult = max(0.6, min(1.8, float(top_text_scale_pct) / 100.0))
    font_size = max(18, round(base_font * (out_w / 1080) * scale_mult))

    max_chars = max(12, min(28, int((out_w * 0.82) / max(10, font_size * 0.56))))
    lines = textwrap.wrap(
        clean,
        width=max_chars,
        break_long_words=True,
        break_on_hyphens=True,
    ) or [clean]
    line_height = round(font_size * 1.32)

    clamped_y = max(3.0, min(92.0, float(top_y_pct if top_y_pct is not None else 17.0)))
    start_y = round(out_h * (clamped_y / 100.0))
    start_y = max(8, min(out_h - len(lines) * line_height - 8, start_y))

    if top_x_pct is not None:
        clamped_x = max(5.0, min(95.0, float(top_x_pct)))
        raw_x = f"max(8,min(w-text_w-8,{out_w * (clamped_x / 100.0):.1f}-text_w/2))"
        x_expr = escape_ff_expr(raw_x)
    else:
        x_expr = "(w-text_w)/2"

    ff_font_col = _hex_to_ff_color(top_text_color, 1.0)
    if top_bg_enabled:
        ff_box_col = _hex_to_ff_color(top_bg_color, top_bg_opacity)
        box_opts = f"box=1:boxcolor={ff_box_col}:boxborderw={max(6, round(font_size * 0.25))}:borderw=0:"
    else:
        box_opts = "borderw=4:bordercolor=0x050505:shadowcolor=0x050505@0.75:shadowx=0:shadowy=3:"

    filters: list[str] = []
    temp_files: list[Path] = []
    for idx, line in enumerate(lines):
        txt_name = f"top_{clip_idx}_{idx}_{uuid.uuid4().hex[:6]}.txt"
        txt_path = work_dir / txt_name
        txt_path.write_text(line, encoding="utf-8")
        temp_files.append(txt_path)
        y_pos = start_y + idx * line_height
        filters.append(
            f"drawtext={font_opt}textfile={txt_name}:reload=0:expansion=none:"
            f"fontcolor={ff_font_col}:fontsize={font_size}:"
            f"{box_opts}"
            f"x={x_expr}:y={y_pos}"
        )
    return filters, temp_files


def _append_overlays_and_encode(
    cmd_inputs: list[str],
    fc_parts: list[str],
    cur_label: str,
    target_file: Path,
    work_dir: Path,
    clip_idx: int,
    clip_start: float,
    clip_dur: float,
    words,
    out_w: int,
    out_h: int,
    fps: str,
    top_text: str,
    top_x_pct: float | None,
    top_y_pct: float | None,
    top_text_scale_pct: float,
    caption_x_pct: float,
    caption_y_pct: float,
    caption_scale_pct: float,
    logo_path: Path | None,
    logo_x_pct: float | None,
    logo_y_pct: float | None,
    logo_scale_pct: float | None,
    clip_filter: str,
    caption_color: str,
    caption_highlight_color: str,
    caption_bg_enabled: bool,
    caption_bg_color: str,
    caption_bg_opacity: float,
    top_text_color: str,
    top_bg_enabled: bool,
    top_bg_color: str,
    top_bg_opacity: float,
    paced_emphasis: bool,
    clean_motion: bool,
    premium_encode: bool,
    audio_polish: bool,
    loop_cut: bool,
    job: str | None,
    gain: float = 0.0,
    check: tuple | None = None,
    stills: Path | None = None,
    captions: bool = True,
):
    has_logo = bool(logo_path and logo_path.exists())

    if clean_motion:
        nxt = "v_sharp"
        fc_parts.append(f"[{cur_label}]unsharp=5:5:0.35:5:5:0.0[{nxt}]")
        cur_label = nxt

    filter_expr = filter_chain(clip_filter)
    if filter_expr:
        nxt = "v_flt"
        fc_parts.append(f"[{cur_label}]{filter_expr}[{nxt}]")
        cur_label = nxt

    temp_sub: Path | None = None
    temp_top_files: list[Path] = []
    beeps: list[tuple[float, float]] = []

    if words is not None:
        ws = [
            {
                "s": max(0.0, float(w["s"]) - clip_start),
                "e": min(clip_dur, max(0.05, float(w["e"]) - clip_start)),
                "w": w["w"],
            }
            for w in words
            if float(w["e"]) > clip_start and float(w["s"]) < (clip_start + clip_dur)
        ]
        beeps = [(max(0.0, w["s"] - 0.03), w["e"] + 0.03) for w in ws if "***" in w["w"]]
        ass_content, grp_cnt = ass(
            ws,
            out_w,
            out_h,
            has_logo=has_logo,
            caption_x_pct=caption_x_pct,
            caption_y_pct=caption_y_pct,
            caption_scale_pct=caption_scale_pct,
            caption_color=caption_color,
            caption_highlight_color=caption_highlight_color,
            caption_bg_enabled=caption_bg_enabled,
            caption_bg_color=caption_bg_color,
            caption_bg_opacity=caption_bg_opacity,
            paced_emphasis=paced_emphasis,
        )
        log(f"[JOB {job or '?'}] Clip {clip_idx + 1} [{clip_start:.1f}s-{clip_start + clip_dur:.1f}s]: {len(ws)} words -> {grp_cnt} subtitle lines")
        sub_name = f"c{clip_idx}_{uuid.uuid4().hex[:6]}.ass"
        if captions:
            temp_sub = work_dir / sub_name
            temp_sub.write_text(ass_content, encoding="utf-8")
            nxt = "v_sub"
            fc_parts.append(f"[{cur_label}]subtitles={sub_name}[{nxt}]")
            cur_label = nxt

    clean_top = (top_text or "").strip()
    if clean_top:
        top_filters, temp_top_files = build_top_text_filters(
            clean_top,
            out_w=out_w,
            out_h=out_h,
            work_dir=work_dir,
            clip_idx=clip_idx,
            top_x_pct=top_x_pct,
            top_y_pct=top_y_pct,
            top_text_scale_pct=top_text_scale_pct,
            top_text_color=top_text_color,
            top_bg_enabled=top_bg_enabled,
            top_bg_color=top_bg_color,
            top_bg_opacity=top_bg_opacity,
        )
        for tf in top_filters:
            nxt = f"v_top_{len(fc_parts)}"
            fc_parts.append(f"[{cur_label}]{tf}[{nxt}]")
            cur_label = nxt

    extra_inputs = list(cmd_inputs)
    if has_logo:
        logo_idx = extra_inputs.count("-i")
        extra_inputs.extend(["-i", str(logo_path.resolve())])
        scale_pct = max(15.0, min(85.0, float(logo_scale_pct if logo_scale_pct is not None else 45.0)))
        logo_max_w = max(80, round(out_w * (scale_pct / 100.0)))
        logo_max_h = max(50, round(out_h * 0.35))
        lx = max(5.0, min(95.0, float(logo_x_pct if logo_x_pct is not None else 50.0)))
        ly = max(5.0, min(95.0, float(logo_y_pct if logo_y_pct is not None else 86.0)))
        raw_lx = f"max(6,min(W-w-6,{out_w * (lx / 100.0):.1f}-w/2))"
        raw_ly = f"max(6,min(H-h-6,{out_h * (ly / 100.0):.1f}-h/2))"
        x_expr = escape_ff_expr(raw_lx)
        y_expr = escape_ff_expr(raw_ly)
        fc_parts.append(
            f"[{logo_idx}:v]scale={logo_max_w}:{logo_max_h}:force_original_aspect_ratio=decrease:flags=lanczos[lg];"
            f"[{cur_label}][lg]overlay={x_expr}:{y_expr}[outv]"
        )
    else:
        fc_parts.append(f"[{cur_label}]copy[outv]")

    audio_chain = build_audio_polish_filter(enabled=audio_polish, loop_cut=loop_cut, clip_dur=clip_dur, gain=gain)
    voice = "0:a"
    if beeps:
        during = "+".join(f"between(t,{x:.3f},{y:.3f})" for x, y in beeps)
        fc_parts.append(f"[0:a]aresample=48000,aformat=channel_layouts=stereo,volume=0:enable='{during}'[quiet]")
        fc_parts.append(f"sine=frequency=1000:sample_rate=48000:duration={clip_dur:.3f},aformat=channel_layouts=stereo,volume=0.7,volume=0:enable='not({during})'[beep]")
        fc_parts.append("[quiet][beep]amix=inputs=2:duration=first:normalize=0[clean]")
        voice = "clean"
        audio_chain = audio_chain or "anull"
    music = DATA / "music.mp3"
    if music.exists():
        idx = list(extra_inputs).count("-i")
        extra_inputs = [*extra_inputs, "-stream_loop", "-1", "-i", str(music.resolve())]
        fc_parts.append(f"[{voice}]{audio_chain or 'anull'},aresample=48000,asplit=2[voice][key]")
        fc_parts.append(f"[{idx}:a]aresample=48000,volume=0.18[bed]")
        fc_parts.append("[bed][key]sidechaincompress=threshold=0.03:ratio=8:attack=20:release=400[duck]")
        fc_parts.append("[voice][duck]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.84:level=false[outa]")
        audio_map = "[outa]"
    elif audio_chain:
        fc_parts.append(f"[{voice}]{audio_chain}[outa]")
        audio_map = "[outa]"
    else:
        audio_map = "0:a?"

    cmd = ["ffmpeg", "-y", *extra_inputs, "-filter_complex", ";".join(fc_parts), "-map", "[outv]", "-map", audio_map, "-shortest"]
    if fps in {"24", "30", "50", "60"}:
        cmd.extend(["-r", fps])
    cmd.extend(pick_video_encoder_args(premium_encode))
    audio_br = "256k" if premium_encode else "192k"
    cmd.extend(
        [
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            audio_br,
            "-ar",
            "48000",
            "-movflags",
            "+faststart",
            str(target_file.resolve()),
        ]
    )
    if check:
        cmd.extend(["-map", f"[{check[0]}]", "-f", "rawvideo", "-pix_fmt", "bgr24", str(check[1].resolve())])
    if stills:
        cmd.extend(["-map", "[stl]", "-fps_mode", "passthrough", "-q:v", "2", str(stills.resolve())])
    try:
        run(cmd, cwd=work_dir, job=job)
    finally:
        for p in [temp_sub, *temp_top_files]:
            if p and p.exists():
                try:
                    p.unlink()
                except Exception:
                    pass


def source_fps(src: Path) -> float:
    try:
        out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=avg_frame_rate", "-of", "csv=p=0", str(src)], text=True, timeout=30)
        num, den = out.strip().strip(",").split("/")
        return float(num) / float(den)
    except Exception:
        return 60.0


def _skipped(w) -> bool:
    return bool(w.get("cut")) or (_tok(w) in FILLERS and not w.get("keep"))


def plan_jump_cuts(words, a: float, b: float, max_gap: float = 0.45):
    """Return (keep_segments, remapped_words) without pauses, fillers and words removed in the review."""
    segs, out, t = [], [], 0.0
    live = [k for k, w in enumerate(words) if float(w["e"]) > a and float(w["s"]) < b and not _skipped(w)]
    if not live:
        return [], []
    start, group = a, [words[live[0]]]

    def close(end):
        nonlocal t
        segs.append((start, end))
        for w in group:
            out.append({"w": w["w"], "s": round(t + max(0.0, float(w["s"]) - start), 3),
                        "e": round(t + max(0.05, min(end, float(w["e"])) - start), 3)})
        t += end - start

    for p, k in zip(live, live[1:]):
        prev, w = words[p], words[k]
        ps, pe, ws = float(prev["s"]), float(prev["e"]), float(w["s"])
        dropped = k - p > 1
        sentence = str(prev["w"]).endswith((".", "!", "?"))
        if ws - pe > max_gap or dropped or sentence:
            if ws - pe > max_gap or dropped:
                # Never let the edge of a removed word slip in
                end = max(ps + 0.05, min(pe + 0.12, float(words[p + 1]["s"])))
                nxt = max(end, ws - 0.08, min(ws, float(words[k - 1]["e"])) if dropped else 0.0)
            else:
                end = nxt = max(ps + 0.05, ws)
            close(end)
            start, group = nxt, []
        group.append(w)
    close(max(b, start + 0.1))
    return segs, out


def apply_edit(clip: dict, words: list[dict], edit: dict | None) -> tuple[dict, list[dict] | None]:
    """The clip and transcript after the review: which words stay, and their corrected text."""
    if not edit or not words:
        return clip, words
    keep = {int(i) for i in edit["keep"] if 0 <= int(i) < len(words)}
    if not keep:
        raise HTTPException(400, "Keep at least one word.")
    text = {int(k): v for k, v in edit["text"].items()}
    out = [{**w, "w": text.get(k, w["w"]), "keep": k in keep, "cut": k not in keep} for k, w in enumerate(words)]
    lo, hi = min(keep), max(keep)
    return {**clip, "start": _lead_in(words, lo), "end": _tail_out(words, hi, float(words[hi]["e"]) + MAX_PAD)}, out


def clean_hide_settings(mode, x, y, w, h) -> dict:
    """Band over the old captions, in percent of the source picture."""
    mode = mode if mode in {"cut", "blur"} else "off"
    x = max(0.0, min(98.0, float(x)))
    y = max(0.0, min(98.0, float(y)))
    return {"hide_mode": mode, "hide_x_pct": x, "hide_y_pct": y,
            "hide_w_pct": max(2.0, min(100.0 - x, float(w))), "hide_h_pct": max(2.0, min(100.0 - y, float(h)))}


def plan_hide(hide: dict, src_w: int, src_h: int) -> tuple[str, int]:
    """Return (filter prefix, new source height). The preview in index.html uses the same rules."""
    mode = hide.get("hide_mode", "off")
    if mode == "off":
        return "", src_h
    y, h = float(hide["hide_y_pct"]) / 100, float(hide["hide_h_pct"]) / 100
    if mode == "cut":
        # Drop the band and everything between it and the nearest edge
        top, bottom = (0.0, y) if y + h / 2 >= 0.5 else (y + h, 1.0)
        keep = int(src_h * (bottom - top)) // 2 * 2
        if keep >= src_h * 0.4:
            return f"crop={src_w // 2 * 2}:{keep}:0:{int(src_h * top) // 2 * 2}:exact=1,", keep
        log("[HIDE] Band is too close to the middle to cut off; blurring it instead.")
    bx = int(src_w * float(hide["hide_x_pct"]) / 100) // 2 * 2
    by = int(src_h * y) // 2 * 2
    bw = max(8, min(src_w - bx, int(src_w * float(hide["hide_w_pct"]) / 100)) // 2 * 2)
    bh = max(8, min(src_h - by, int(src_h * h)) // 2 * 2)
    sigma = max(12.0, bh * 0.3)
    return (f"split[hbase][hband];[hband]crop={bw}:{bh}:{bx}:{by},gblur=sigma={sigma:.1f}:steps=3[hblur];"
            f"[hbase][hblur]overlay={bx}:{by},"), src_h


def _without(segs, words, drops):
    """Take extra source ranges out of a cut and move the captions along."""
    out = []
    for s0, e0 in segs:
        parts = [(s0, e0)]
        for x, y in drops:
            parts = [q for p0, p1 in parts for q in ((p0, min(p1, x)), (max(p0, y), p1)) if q[1] - q[0] > 0.05]
        out += parts
    if not out:
        return segs, words
    old, new, t = [], [], 0.0
    for s0, e0 in segs:
        old.append((t, s0, e0))
        t += e0 - s0
    t = 0.0
    for s0, e0 in out:
        new.append((t, s0, e0))
        t += e0 - s0

    def move(x):
        src_t = next((s0 + x - o for o, s0, e0 in old if x <= o + e0 - s0 + 1e-3), old[-1][2])
        for o, s0, e0 in new:
            if src_t <= e0:
                return o + max(0.0, src_t - s0), s0 <= src_t
        return t, False

    moved = []
    for w in words or []:
        (x, ok), (y, _) = move(float(w["s"])), move(float(w["e"]))
        if ok or y - x > 0.08:
            moved.append({**w, "s": round(x, 3), "e": round(max(y, x + 0.05), 3)})
    return out, (moved if words is not None else None)


def render(src: Path, d: Path, i: int, c: dict, words, *args, **kw):
    """Hide old captions, tighten pacing, add punch-ins and the opening line, then render as usual."""
    a, b = float(c["start"]), float(c["end"])
    hide = {k: kw.pop(k) for k in ("hide_mode", "hide_x_pct", "hide_y_pct", "hide_w_pct", "hide_h_pct") if k in kw}
    report = kw.get("report")
    kw["gain"] = float(c.get("gain") or 0)
    kw["loop_cut"] = c.get("opening") == "loop"
    teaser = c.get("_teaser") if c.get("opening") == "strong" else None
    loop = (c.get("_loop") or {}) if kw["loop_cut"] else {}
    kw["seamless"] = bool(loop.get("lead"))
    segs, new_words = [], None
    edited = any("cut" in w for w in words or [])
    if words and (edited or os.getenv("JUMP_CUTS", "1") != "0"):
        segs, new_words = plan_jump_cuts(words, a, b)
    W, H = int(kw.get("src_w", 1920)) // 2 * 2, int(kw.get("src_h", 1080)) // 2 * 2
    hide_filter, H = plan_hide(hide, W, H)
    silent = not has_audio(src)
    drops = [q for q in c.get("drops") or [] if q[1] > a and q[0] < b]
    lead = []
    if teaser and not silent:
        lead = [w for w in words or [] if float(w["s"]) < teaser["end"] - 0.02 and float(w["e"]) > teaser["start"] + 0.02]
        if any(_skipped(w) for w in lead) or not (a - 0.1 <= teaser["start"] and teaser["end"] <= b + 0.3):
            lead = []
    if len(segs) < 2:
        if not hide_filter and not silent and not drops and not lead and not loop.get("lead"):
            kw["shot_key"] = (str(d), i, round(a, 2), round(b, 2), "")
            if report is not None:
                report.update(map=[(0.0, b - a, a)], silent=False)
            _render_clip(src, d, i, c, words, *args, **kw)
            return b - a
        segs = [(a, b)]
        new_words = None if words is None else [
            {"w": w["w"], "s": max(0.0, float(w["s"]) - a), "e": min(b, float(w["e"])) - a}
            for w in words if float(w["e"]) > a and float(w["s"]) < b
        ]
    if drops:
        segs, new_words = _without(segs, new_words, drops)
    kw["shot_key"] = (str(d), i, tuple(round(x, 2) for seg in segs for x in seg), hide_filter, bool(lead), loop.get("lead"))
    n, offset = len(segs), 0.0
    fc = [f"[0:v]{hide_filter}split={n}" + "".join(f"[v{k}]" for k in range(n)),
          f"[{1 if silent else 0}:a]asplit={n}" + "".join(f"[a{k}]" for k in range(n))]
    extra, joined, mapped = [], "", []
    if lead:
        # The strongest line plays first, slightly closer, then the story starts from the beginning
        ts, te = float(teaser["start"]), float(teaser["end"])
        offset = te - ts
        extra = ["-ss", f"{ts:.3f}", "-t", f"{offset:.3f}", "-i", str(src.resolve())]
        own = re.sub(r"\[h(\w+)\]", r"[t\1]", hide_filter)
        fc.append(f"[1:v]{own}trim=0:{offset:.3f},setpts=PTS-STARTPTS,crop=iw/1.08:ih/1.08:(iw-ow)/2:(ih-oh)*0.35,scale={W}:{H},setsar=1[tease]")
        fc.append(f"[1:a]atrim=0:{offset:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.01,afade=t=out:st={offset - 0.04:.3f}:d=0.04[teasea]")
        joined = "[tease][teasea]"
        mapped.append((0.0, offset, ts))
        new_words = [{"w": w["w"], "s": round(max(0.0, float(w["s"]) - ts), 3), "e": round(min(offset, float(w["e"]) - ts), 3)} for w in lead] + [
            {**w, "s": round(w["s"] + offset, 3), "e": round(w["e"] + offset, 3)} for w in new_words or []]
    zoomed, since, at = False, 0.0, offset
    for k, (s0, e0) in enumerate(segs):
        if k and since >= 4.0:
            zoomed, since = not zoomed, 0.0
        since += e0 - s0
        mapped.append((at, at + e0 - s0, s0))
        at += e0 - s0
        zoom = "crop=iw/1.05:ih/1.05:(iw-ow)/2:(ih-oh)*0.35," if zoomed else ""
        fc.append(f"[v{k}]trim={s0 - a:.3f}:{e0 - a:.3f},setpts=PTS-STARTPTS,{zoom}scale={W}:{H},setsar=1[tv{k}]")
        fc.append(f"[a{k}]atrim={s0 - a:.3f}:{e0 - a:.3f},asetpts=PTS-STARTPTS,"
                  f"afade=t=in:d=0.01,afade=t=out:st={max(0.0, e0 - s0 - 0.01):.3f}:d=0.01[ta{k}]")
        joined += f"[tv{k}][ta{k}]"
    tail_n = 0
    if loop.get("lead"):
        # What was said just before the clip: its last picture and sound are followed by the first ones in the recording itself
        ts, te = loop["lead"]
        parts, spoken = plan_jump_cuts(loop["lead_words"], ts, te)
        tail_n = len(parts)
        extra = ["-ss", f"{ts:.3f}", "-t", f"{te - ts:.3f}", "-i", str(src.resolve())]
        own = re.sub(r"\[h(\w+)\]", r"[t\1]", hide_filter)
        side = 2 if silent else 1
        fc.append(f"[{side}:v]{own}split={tail_n}" + "".join(f"[lv{k}]" for k in range(tail_n)))
        fc.append((f"[{side}:a]" if not silent else f"anullsrc=r=48000:cl=stereo,atrim=0:{te - ts:.3f},") + f"asplit={tail_n}" + "".join(f"[la{k}]" for k in range(tail_n)))
        new_words = [*(new_words or []), *({**w, "s": round(w["s"] + at, 3), "e": round(w["e"] + at, 3)} for w in spoken)]
        for k, (s0, e0) in enumerate(parts):
            mapped.append((at, at + e0 - s0, s0))
            at += e0 - s0
            fc.append(f"[lv{k}]trim={s0 - ts:.3f}:{e0 - ts:.3f},setpts=PTS-STARTPTS,scale={W}:{H},setsar=1[tl{k}]")
            fade = f",afade=t=out:st={max(0.0, e0 - s0 - 0.01):.3f}:d=0.01" if k < tail_n - 1 else ""
            fc.append(f"[la{k}]atrim={s0 - ts:.3f}:{e0 - ts:.3f},asetpts=PTS-STARTPTS,afade=t=in:d=0.01{fade}[tla{k}]")
            joined += f"[tl{k}][tla{k}]"
    fc.append(f"{joined}concat=n={n + bool(lead) + tail_n}:v=1:a=1[v][au]")
    if report is not None:
        report.update(map=mapped, silent=silent)
    tight = d / f"tight_{uuid.uuid4().hex[:8]}.mkv"
    quiet = ["-f", "lavfi", "-t", f"{b - a:.3f}", "-i", "anullsrc=r=48000:cl=stereo"] if silent else []
    try:
        run(["ffmpeg", "-y", "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", str(src.resolve()), *quiet, *extra,
             "-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[au]", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "12", "-c:a", "pcm_s16le", str(tight.resolve())], job=job_of(kw))
        clip = {**c, "start": 0.0, "end": at}
        kw["src_w"], kw["src_h"] = W, H
        _render_clip(tight, d, i, clip, new_words, *args, **kw)
        return clip["end"]
    finally:
        _safe_delete_file(tight)


def job_of(kw: dict):
    return kw.get("job")


def _render_clip(
    src: Path,
    d: Path,
    i: int,
    c: dict,
    words,
    resolution: str = "1080p",
    fps: str = "60",
    aspect_ratio: str = "9:16",
    fit_mode: str = "crop",
    src_w: int = 1920,
    src_h: int = 1080,
    top_text: str = "",
    top_x_pct: float | None = None,
    top_y_pct: float | None = None,
    top_text_scale_pct: float = 100.0,
    caption_x_pct: float = 50.0,
    caption_y_pct: float = 73.0,
    caption_scale_pct: float = 100.0,
    logo_path: Path | None = None,
    logo_x_pct: float | None = None,
    logo_y_pct: float | None = None,
    logo_scale_pct: float | None = None,
    clip_filter: str = "none",
    caption_color: str = "#FFFFFF",
    caption_highlight_color: str = "#FACC15",
    caption_bg_enabled: bool = True,
    caption_bg_color: str = "#000000",
    caption_bg_opacity: float = 0.65,
    top_text_color: str = "#FFFFFF",
    top_bg_enabled: bool = True,
    top_bg_color: str = "#000000",
    top_bg_opacity: float = 0.70,
    paced_emphasis: bool = True,
    smart_framing: bool = True,
    clean_motion: bool = True,
    premium_encode: bool = True,
    audio_polish: bool = True,
    loop_cut: bool = False,
    split_top_x: float | None = None,
    split_bottom_x: float | None = None,
    shot_key: tuple | None = None,
    out_filename: str | None = None,
    job: str | None = None,
    gain: float = 0.0,
    report: dict | None = None,
    seamless: bool = False,
    auto_place: bool = False,
    captions: bool = True,
    backdrop: str = "black",
):
    check_cancelled(job)
    a, b = float(c["start"]), float(c["end"])
    dur = max(0.5, b - a)
    out_w, out_h = compute_output_size(aspect_ratio, resolution, src_w, src_h)
    if fps == "original":
        fps = str(min((24, 30, 50, 60), key=lambda f: abs(f - source_fps(src))))
    fps_val = fps if fps in {"24", "30", "50", "60"} else "60"
    if fps_val == "60" and source_fps(src) <= 35:
        fps_val = "30"
    target_file = d / (out_filename or f"clip{i}.mp4")

    cmd_inputs = ["-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-i", str(src.resolve())]
    shots = plan_shots(src, a, b, src_w, src_h, fit_mode, smart_framing, (split_top_x, split_bottom_x), cache_key=shot_key, job=job, out_w=out_w, out_h=out_h)
    if seamless and loop_cut:
        close_camera(shots)
    if auto_place and (top_text or "").strip():
        try:
            found = place_hook(shots, src, a, dur, src_w, src_h, (out_w, out_h), {
                "top_text": top_text, "top_x_pct": top_x_pct, "top_y_pct": top_y_pct, "top_text_scale_pct": top_text_scale_pct, "caption_x_pct": caption_x_pct,
                "caption_y_pct": caption_y_pct, "caption_scale_pct": caption_scale_pct, "has_captions": bool(words) and captions}, job)
        except JobCancelledError:
            raise
        except Exception as exc:
            log(f"[HOOK] Place not checked: {exc}")
            found = None
        if found is not None:
            log(f"[HOOK] Moved from {top_y_pct}% to {found}% to stay clear of the head")
            top_y_pct = found
        if report is not None:
            report["hook_y"] = top_y_pct
    fc_parts = build_stage(shots, a, dur, out_w, out_h, src_w, src_h, fps_val, backdrop)
    label, check, stills = "stage", None, None
    if report is not None:
        size = (_even(CHECK_H * out_w / out_h), CHECK_H)
        check = ("chk", d / f"check_{uuid.uuid4().hex[:8]}.raw")
        every = max(1.0, dur / 24)
        stills = d / f"still{i}_%03d.jpg" if report.get("covers") else None
        fc_parts.append(f"[{label}]split={3 if stills else 2}[main][small]{'[big]' if stills else ''};[small]fps={CHECK_FPS},trim=duration={dur:.3f},scale={size[0]}:{size[1]}[chk]")
        if stills:
            fc_parts.append(f"[big]select='isnan(prev_selected_t)+gte(t-prev_selected_t,{every:.3f})',trim=duration={dur:.3f},format=yuvj420p[stl]")
        label = "main"
        report.update(size=size, out=(out_w, out_h))
    if loop_cut:
        jump = picture_jump(src, a, b)
        moved = len(shots) > 1 or any(sh.get("path") for sh in shots)
        if seamless and shots[0]["kind"] == shots[-1]["kind"]:
            # Same recording on both sides of the restart, and the camera was brought back to where it began
            moved, jump = False, 0.0 if jump < 0.12 else jump
        if report is not None:
            report["zoom"] = jump > 0.03 or moved
        if jump > 0.03 or moved:
            # The clip ends zooming in and starts zooming out, so the restart reads as one move
            z = f"1+0.16*pow(max(0,1-on/{fps_val}/0.3),3)+0.16*pow(max(0,1-({dur:.3f}-on/{fps_val})/0.3),3)"
            fc_parts.append(f"[{label}]zoompan=z='{z}':x='iw/2-iw/zoom/2':y='(ih-ih/zoom)*0.42':d=1:s={out_w}x{out_h}:fps={fps_val}[looped]")
            label = "looped"

    try:
        _append_overlays_and_encode(
            cmd_inputs=cmd_inputs,
            fc_parts=fc_parts,
            cur_label=label,
            target_file=target_file,
            work_dir=d,
            clip_idx=i,
            clip_start=a,
            clip_dur=dur,
            words=words,
            out_w=out_w,
            out_h=out_h,
            fps=fps_val,
            top_text=top_text,
            top_x_pct=top_x_pct,
            top_y_pct=top_y_pct,
            top_text_scale_pct=top_text_scale_pct,
            caption_x_pct=caption_x_pct,
            caption_y_pct=caption_y_pct,
            caption_scale_pct=caption_scale_pct,
            logo_path=logo_path,
            logo_x_pct=logo_x_pct,
            logo_y_pct=logo_y_pct,
            logo_scale_pct=logo_scale_pct,
            clip_filter=clip_filter,
            caption_color=caption_color,
            caption_highlight_color=caption_highlight_color,
            caption_bg_enabled=caption_bg_enabled,
            caption_bg_color=caption_bg_color,
            caption_bg_opacity=caption_bg_opacity,
            top_text_color=top_text_color,
            top_bg_enabled=top_bg_enabled,
            top_bg_color=top_bg_color,
            top_bg_opacity=top_bg_opacity,
            paced_emphasis=paced_emphasis,
            clean_motion=clean_motion,
            premium_encode=premium_encode,
            audio_polish=audio_polish,
            loop_cut=loop_cut,
            job=job,
            gain=gain,
            check=check,
            stills=stills,
            captions=captions,
        )
        if check:
            report["raw"] = check[1].read_bytes()
    finally:
        if check:
            check[1].unlink(missing_ok=True)


def place_hook(shots: list[dict], src: Path, a: float, dur: float, src_w: int, src_h: int, out: tuple, kw: dict, job: str | None) -> float | None:
    """Height for the hook (percent) where it does not cover a head. None keeps the chosen place."""
    w, h = _even(CHECK_H * out[0] / out[1]), CHECK_H
    fps = min(2.0, max(0.5, 24 / dur))
    fc = build_stage(shots, a, dur, w, h, src_w, src_h, "24")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{a:.3f}", "-t", f"{dur:.3f}", "-i", str(src.resolve()), "-filter_complex",
                        ";".join([*fc, f"[stage]fps={fps:.3f}[o]"]), "-map", "[o]", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, timeout=600)
    check_cancelled(job)
    frames = np.frombuffer(r.stdout[:len(r.stdout) // (w * h * 3) * w * h * 3], np.uint8).reshape(-1, h, w, 3)
    heads = []
    for f in frames:
        for o in find_faces(np.ascontiguousarray(f)):
            if o["w"] >= 0.07 * w:
                # A face box stops at the forehead: add the hair
                heads.append(((o["x"] - 0.1 * o["w"]) / w, (o["y"] - 0.22 * o["h"]) / h, (o["x"] + 1.1 * o["w"]) / w, (o["y"] + o["h"]) / h))
    if len(heads) < 0.2 * len(frames) or not heads:
        return None
    caps = text_boxes({**kw, "top_text": ""}, [1] if kw.get("has_captions") else None, *out).get("captions")

    def cost(y: float) -> float:
        box = text_boxes({**kw, "top_y_pct": y}, None, *out)["hook"]
        tall, wide = box[3] - box[1], box[2] - box[0]
        hidden = sum(max(0, min(q[2], box[2]) - max(q[0], box[0])) * max(0, min(q[3], box[3]) - max(q[1], box[1])) for q in heads) / (len(frames) * tall * wide)
        clash = caps and box[1] < caps[3] + 0.015 and box[3] > caps[1] - 0.015
        # The apps draw their own buttons at the very top and in the lower part
        edge = max(0, 7 - y) * 0.04 + max(0, 100 * box[3] - 80) * 0.03
        return hidden + (5 if clash else 0) + edge

    now = float(kw.get("top_y_pct") if kw.get("top_y_pct") is not None else 17)
    here = cost(now)
    if here < 0.08:
        return None
    best = min((q / 2 for q in range(14, 160)), key=lambda y: cost(y) + abs(y - now) * 0.002 + (0.25 if y > 45 else 0))
    return round(best, 1) if cost(best) < here - 0.05 else None


class Eta:
    """Live progress and time left. Speeds are remembered between jobs, so estimates improve with use."""
    ORDER = ("speech", "ai", "hooks", "render")
    FILE = DATA / "_speed.json"

    def __init__(self):
        self.t0 = self.step_t0 = time.time()
        self.ph: dict = {}
        self.shown = 2.0
        self.ready = False
        try:
            self.saved = json.loads(self.FILE.read_text())
        except Exception:
            self.saved = {}

    def plan(self, name: str, units: float, key: str = "") -> None:
        old = self.ph.get(name, {})
        self.ph[name] = {"done": 0.0, "start": None, "end": None, "last": None, **old, "units": max(0.0, units), "key": f"{name}:{key}"}

    def done(self, name: str, units: float) -> None:
        """Call with 0 when the phase starts, then with the number of units finished so far."""
        p = self.ph.get(name)
        if not p:
            return
        now = time.time()
        p["start"] = p["start"] or now
        if units > p["done"] or p["last"] is None:
            p["done"], p["last"] = units, now
        if units >= p["units"]:
            self.finish(name)

    def finish(self, name: str) -> None:
        p = self.ph.get(name)
        if not p or p["end"]:
            return
        p["end"] = time.time()
        if p["start"] and p["units"] and p["done"] >= p["units"]:
            self.saved[p["key"]] = round((p["end"] - p["start"]) / p["units"], 4)
            try:
                self.FILE.write_text(json.dumps(self.saved))
            except OSError:
                pass

    def left(self) -> tuple[float, bool]:
        """(seconds left, whether every remaining phase could be estimated)"""
        total, sure, now = 0.0, True, time.time()
        for name in self.ORDER:
            p = self.ph.get(name)
            if not p or p["end"] or not p["units"]:
                continue
            rate = self.saved.get(p["key"])
            if p["done"] > 0 and p["last"] > p["start"]:
                measured = (p["last"] - p["start"]) / p["done"]
                share = min(1.0, 2 * p["done"] / p["units"]) if rate else 1.0
                rate = measured * share + (rate or 0) * (1 - share)
            if rate is None:
                sure = False
                continue
            todo = (p["units"] - p["done"]) * rate
            if p["last"]:
                todo -= min(now - p["last"], 0.9 * min(rate, todo))
            total += max(0.0, todo)
        return total, sure

    def percent(self) -> int:
        if not self.ready:
            return int(self.shown)
        spent = time.time() - self.t0
        left, sure = self.left()
        if sure and left + spent > 0:
            value = 100 * spent / (spent + left)
        else:
            # No speed known yet for a later phase: count finished work instead
            weight = {"speech": 30, "ai": 25, "hooks": 5, "render": 40}
            value = sum(w * (1 if self.ph[n]["end"] else self.ph[n]["done"] / self.ph[n]["units"])
                        for n, w in weight.items() if n in self.ph and self.ph[n]["units"])
        self.shown = max(self.shown, min(98.0, value))
        return int(self.shown)


def eta_of(job: str | None) -> Eta:
    return JOBS.get(job or "", {}).get("_eta") or Eta()


def set_step_timing(J: dict, step_name: str, elapsed: float, done: bool = False):
    durations = dict(J.get("step_durations") or {})
    durations[step_name] = round(elapsed, 2)
    J["step_durations"] = durations
    J["total_elapsed"] = round(sum(durations.values()), 2)
    if J.get("_eta"):
        J["_eta"].step_t0 = time.time()
    if done:
        J["last_step_elapsed"] = round(elapsed, 2)


def work(
    job: str,
    url: str,
    resolution: str,
    fps: str,
    clip_duration: int,
    max_clips: int,
    aspect_ratio: str,
    fit_mode: str,
    moment_mode: str,
    enable_transcription: bool,
    whisper_language: str,
    whisper_vad: bool,
    top_text_mode: str,
    top_text: str,
    custom_top_texts: list[str],
    logo_name: str,
    logo_scale_pct: float = 35.0,
    logo_x_pct: float = 50.0,
    logo_y_pct: float = 86.0,
    top_x_pct: float = 50.0,
    top_y_pct: float = 17.0,
    top_text_scale_pct: float = 100.0,
    caption_x_pct: float = 50.0,
    caption_y_pct: float = 73.0,
    caption_scale_pct: float = 100.0,
    clip_filter: str = "none",
    caption_color: str = "#FFFFFF",
    caption_highlight_color: str = "#FACC15",
    caption_bg_enabled: bool = True,
    caption_bg_color: str = "#000000",
    caption_bg_opacity: float = 0.65,
    top_text_color: str = "#FFFFFF",
    top_bg_enabled: bool = True,
    top_bg_color: str = "#000000",
    top_bg_opacity: float = 0.70,
    paced_emphasis: bool = True,
    smart_framing: bool = True,
    clean_motion: bool = True,
    retention_scoring: bool = True,
    variant_count: int = 1,
    hook_style: str = "auto",
    hook_source: str = "mix",
    backdrop: str = "black",
    premium_encode: bool = True,
    audio_polish: bool = True,
    trim_silence: bool = True,
    loop_cut: bool = False,
    split_top_x: float | None = None,
    split_bottom_x: float | None = None,
    hide: dict | None = None,
    strong_first: bool = True,
    quality_check: bool = True,
):
    hide = hide or {}
    d, J = DATA / job, JOBS[job]
    job_start = time.perf_counter()
    camp = campaign_of(J)
    if camp:
        # Rules the studio can apply itself
        if camp["no_logo"] and logo_name:
            logo_name = ""
            notice(job, "This campaign allows no other watermark, so your logo was left out.")
        if camp["both_speakers"] and fit_mode != "fit" or camp["no_split"] and fit_mode == "podcast_split":
            fit_mode = "fit"
            notice(job, "This campaign's rules need the whole picture, so the framing was set to “Whole video”.")
        if camp["keep_order"] and (loop_cut or strong_first):
            loop_cut = strong_first = False
            notice(job, "This campaign forbids cuts that change what was said, so every clip starts normally and keeps the original order.")
        if camp["min_seconds"] and moment_mode != "whole" and clip_duration < camp["min_seconds"] + 3:
            clip_duration = int(camp["min_seconds"] + 3)
            notice(job, f"Clips were made longer: this campaign asks for at least {camp['min_seconds']:.0f} seconds.")
        if camp["english_only"] and whisper_language == "auto":
            whisper_language = "en"
        if camp["hook_required"] and top_text_mode == "none":
            top_text_mode = "auto"
            notice(job, "This campaign asks for a hook text, so one was written for every clip.")
    bleep = bool(J.get("_bleep") or (camp and camp["bleep"]))
    show_captions = bool(enable_transcription)
    enable_transcription = show_captions or bleep or loop_cut or strong_first or moment_mode in {"ollama", "whole"} or (top_text_mode or "auto") == "auto" or int(variant_count) > 1
    auto_place = bool(J.get("_auto_place", True))
    want_covers = bool(J.get("_covers", True)) and not (camp and camp["no_cover"])
    if moment_mode == "whole":
        max_clips = 1
    logo_path = (d / logo_name) if logo_name else None
    logo_url = f"/files/{job}/{logo_name}" if logo_name else ""
    eta = J["_eta"] = Eta()
    try:
        check_cancelled(job)
        t0 = time.perf_counter()
        log(
            f"[JOB {job}] Step 1: Fetching video (mode={fit_mode}, moments={moment_mode}, loop_cut={loop_cut}, "
            f"ratio={aspect_ratio}, res={resolution}, fps={fps}, premium={premium_encode}, audio_polish={audio_polish})"
        )
        J.update(status="Fetching video", detail="Preparing source video...", progress=10)
        if J.get("_src"):
            src = DATA / J["_src"]
        else:
            src = keep_source(ingest(d, url, job=job))
            J["_src"] = f"_sources/{src.name}"
            try:
                J["name"] = (d / "title.txt").read_text(encoding="utf-8").strip().splitlines()[0][:120] or J["name"]
            except (OSError, IndexError):
                pass
        if not src.is_file():
            raise RuntimeError("The video is no longer in the studio. Add it again.")
        os.utime(src)
        check_cancelled(job)
        vid_duration, src_w, src_h = get_video_info(src)
        dt1 = time.perf_counter() - t0
        set_step_timing(J, "Fetching video", dt1, done=True)
        log(f"[JOB {job}] Step 1 finished in {dt1:.2f}s ({src.name}, {src_w}x{src_h}, {vid_duration:.1f}s).")

        v_count = max(1, min(3, int(variant_count)))
        render_key = f"{resolution}/{premium_encode}/{fit_mode}/{fps}"
        eta.plan("render", max_clips * v_count, render_key)
        if enable_transcription:
            eta.plan("speech", vid_duration, J.get("_whisper") or "default")
            try:
                model = job_model(job)
                if moment_mode == "ollama":
                    eta.plan("ai", math.ceil(vid_duration / 360), model)
                if (top_text_mode or "auto") == "auto" or (v_count > 1 and top_text_mode != "none"):
                    eta.plan("hooks", max_clips, model)
            except OllamaUnavailable:
                pass
        eta.ready = True

        check_cancelled(job)
        t0 = time.perf_counter()
        if enable_transcription and not has_audio(src):
            log(f"[JOB {job}] Step 2: Video has no sound, so there is nothing to transcribe")
            notice(job, "This video has no sound, so there are no captions and no written hooks.")
            enable_transcription = False
        if enable_transcription:
            log(f"[JOB {job}] Step 2: Transcribing")
            J.update(status="Transcribing", detail="Initializing speech recognition...", progress=25)
            words = transcribe(
                src,
                on_detail=lambda m: J.update(detail=m),
                on_progress=lambda t: (eta.done("speech", t), t and J.update(detail=f"Recognising speech: {clock(t)} of {clock(vid_duration)}")),
                job=job,
                language=whisper_language,
                vad_filter=whisper_vad,
            )
        else:
            log(f"[JOB {job}] Step 2: Transcription skipped by user")
            J.update(status="Transcribing", detail="Transcription disabled (skipped)", progress=40)
            words = None
        eta.done("speech", vid_duration)
        if words is None or not words:
            eta.finish("ai")
            eta.finish("hooks")
        if words is not None and not words:
            notice(job, "No speech was recognised, so there are no captions and no written hooks.")
            words = None
        if words and bleep:
            n_bad = mask_swearing(words)
            if n_bad:
                notice(job, f"{n_bad} swear {'word' if n_bad == 1 else 'words'} will be bleeped.")
        dt2 = time.perf_counter() - t0
        set_step_timing(J, "Transcribing", dt2, done=True)
        log(f"[JOB {job}] Step 2 finished in {dt2:.2f}s.")

        check_cancelled(job)
        t0 = time.perf_counter()
        log(f"[JOB {job}] Step 3: Finding moments (mode={moment_mode})")
        J.update(
            status="Finding moments",
            detail=f"Selecting up to {max_clips} clip(s) ({moment_mode})...",
            progress=50,
        )
        clips = pick_moments(
            words,
            clip_duration,
            max_clips=max_clips,
            duration_fallback=vid_duration,
            moment_mode=moment_mode,
            loop_cut=loop_cut,
            src=src,
            src_w=src_w,
            src_h=src_h,
            job=job,
        )
        if len(clips) < max_clips and moment_mode != "whole":
            notice(job, f"You asked for {max_clips} clips. {len(clips)} {'was' if len(clips) == 1 else 'were'} found that {'is' if len(clips) == 1 else 'are'} good enough and {'does' if len(clips) == 1 else 'do'} not overlap.")
        mode = (top_text_mode or "auto").strip()
        if words and (mode == "auto" or (v_count > 1 and mode != "none")):
            if "hooks" in eta.ph:
                eta.plan("hooks", len(clips), job_model(job))
            for idx, c in enumerate(clips):
                check_cancelled(job)
                eta.done("hooks", idx)
                J.update(detail=f"Writing and checking hooks for clip {idx + 1} of {len(clips)}...")
                c["_hooks"] = make_hooks(c, words, v_count, hook_style, job, hook_source)
                if mode == "auto" and c["_hooks"]:
                    c["title"] = c["_hooks"][0]
                if J.get("_draft", True):
                    c["post_text"] = c["post_draft"] = draft_caption(c, words, job, camp)
            eta.done("hooks", len(clips))
        if mode == "auto":
            # Nothing was written for this clip: the name of the video says more than an empty label
            for c in clips:
                topic = video_topic(job)
                if not c.get("_hooks") and not (c.get("title") or "").strip() and len(topic) <= 60:
                    c["title"] = _clean_single_hook(topic)
        eta.finish("ai")
        eta.finish("hooks")
        dt3 = time.perf_counter() - t0
        set_step_timing(J, "Finding moments", dt3, done=True)
        log(f"[JOB {job}] Step 3 finished in {dt3:.2f}s ({len(clips)} clip(s) selected).")

        J["_meta"] = {
            "src_name": src.name,
            "src": J["_src"],
            "src_w": src_w,
            "src_h": src_h,
            "resolution": resolution,
            "fps": fps,
            "aspect_ratio": aspect_ratio,
            "fit_mode": fit_mode,
            "moment_mode": moment_mode,
            "logo_name": logo_name,
            "logo_url": logo_url,
            "logo_scale_pct": logo_scale_pct,
            "logo_x_pct": logo_x_pct,
            "logo_y_pct": logo_y_pct,
            "top_x_pct": top_x_pct,
            "top_y_pct": top_y_pct,
            "top_text_scale_pct": top_text_scale_pct,
            "caption_x_pct": caption_x_pct,
            "caption_y_pct": caption_y_pct,
            "caption_scale_pct": caption_scale_pct,
            "clip_filter": clip_filter,
            "caption_color": caption_color,
            "caption_highlight_color": caption_highlight_color,
            "caption_bg_enabled": caption_bg_enabled,
            "caption_bg_color": caption_bg_color,
            "caption_bg_opacity": caption_bg_opacity,
            "top_text_color": top_text_color,
            "top_bg_enabled": top_bg_enabled,
            "top_bg_color": top_bg_color,
            "top_bg_opacity": top_bg_opacity,
            "paced_emphasis": paced_emphasis,
            "smart_framing": smart_framing,
            "clean_motion": clean_motion,
            "retention_scoring": retention_scoring,
            "variant_count": v_count,
            "hook_style": hook_style,
            "hook_source": hook_source,
            "backdrop": backdrop,
            "premium_encode": premium_encode,
            "audio_polish": audio_polish,
            "trim_silence": trim_silence,
            "loop_cut": loop_cut,
            "split_top_x": split_top_x,
            "split_bottom_x": split_bottom_x,
            "words": words,
            "hide": hide,
            "quality_check": quality_check,
            "covers": want_covers,
            "auto_place": auto_place,
            "captions": show_captions,
        }
        model = learn()

        t0 = time.perf_counter()
        eta.plan("render", len(clips) * v_count, render_key)
        for i, c in enumerate(clips):
            check_cancelled(job)
            if trim_silence:
                c["start"] = trim_opening_silence(float(c["start"]), float(c["end"]), words, enabled=True)
                c["end"] = trim_trailing_silence(float(c["start"]), float(c["end"]), words, enabled=True)
            if words and (loop_cut or strong_first):
                J.update(status="Rendering clips", detail=f"Choosing how clip {i + 1} of {len(clips)} opens...")
                plan_opening(src, c, words, loop_cut, strong_first, max(1.35 * clip_duration, 30.0 if 20 <= clip_duration <= 30 else 0), job)
            clip_top = resolve_clip_top_text(c, i, top_text_mode, top_text, custom_top_texts)
            a, b = float(c["start"]), float(c["end"])
            clip_transcript = ""
            if words:
                clip_transcript = " ".join(
                    str(w.get("w", "")) for w in words if float(w.get("e", 0)) > a and float(w.get("s", 0)) < b
                )

            r_score = int(c.get("score", 70))
            if retention_scoring:
                r_score = max(1, min(99, r_score + hook_strength(clip_transcript)))
            caption_pack = save_caption_pack_tmp(job, i, clip_top, clip_transcript, why=c.get("why", ""))

            ai_hooks = c.pop("_hooks", [])
            if mode == "auto" and ai_hooks:
                hooks = ai_hooks
            elif clip_top:
                # Your own text is always V1, exactly as typed
                hooks = [clip_top, *[h for h in ai_hooks if h.lower() != clip_top.lower()]][:v_count]
            else:
                hooks = [""]
            if len(hooks) < v_count and i == 0:
                notice(job, f"Only {len(hooks)} different hook(s) were available, so some clips have fewer variants.")

            variants_list, report = [], {"covers": want_covers}
            for vi, v_hook in enumerate(hooks):
                out_name = f"clip{i}.mp4" if vi == 0 else f"clip{i}_v{vi + 1}.mp4"
                step_msg = f"Encoding clip {i + 1}/{len(clips)}" + (f" (V{vi + 1})" if len(hooks) > 1 else "") + f" ({fit_mode}, {resolution}, {fps} fps)..."
                log(f"[JOB {job}] Step 4: {step_msg} | top_text={v_hook!r}")
                eta.done("render", i * v_count + vi)
                J.update(status="Rendering clips", detail=step_msg)
                final_len = render(
                    src,
                    d,
                    i,
                    c,
                    words,
                    resolution=resolution,
                    fps=fps,
                    aspect_ratio=aspect_ratio,
                    fit_mode=fit_mode,
                    src_w=src_w,
                    src_h=src_h,
                    top_text=v_hook,
                    top_x_pct=top_x_pct,
                    top_y_pct=report.get("hook_y", top_y_pct),
                    auto_place=auto_place and vi == 0,
                    captions=show_captions,
                    backdrop=backdrop,
                    top_text_scale_pct=top_text_scale_pct,
                    caption_x_pct=caption_x_pct,
                    caption_y_pct=caption_y_pct,
                    caption_scale_pct=caption_scale_pct,
                    logo_path=logo_path,
                    logo_x_pct=logo_x_pct,
                    logo_y_pct=logo_y_pct,
                    logo_scale_pct=logo_scale_pct,
                    clip_filter=clip_filter,
                    caption_color=caption_color,
                    caption_highlight_color=caption_highlight_color,
                    caption_bg_enabled=caption_bg_enabled,
                    caption_bg_color=caption_bg_color,
                    caption_bg_opacity=caption_bg_opacity,
                    top_text_color=top_text_color,
                    top_bg_enabled=top_bg_enabled,
                    top_bg_color=top_bg_color,
                    top_bg_opacity=top_bg_opacity,
                    paced_emphasis=paced_emphasis,
                    smart_framing=smart_framing,
                    clean_motion=clean_motion,
                    premium_encode=premium_encode,
                    audio_polish=audio_polish,
                    loop_cut=loop_cut,
                    split_top_x=split_top_x,
                    split_bottom_x=split_bottom_x,
                    out_filename=out_name,
                    job=job,
                    report=report if (quality_check or want_covers or auto_place) and vi == 0 else None,
                    **hide,
                )
                variants_list.append({"url": f"/files/{job}/{out_name}", "top_text": v_hook})

            check_cancelled(job)
            c["index"] = i
            c["backdrop"] = backdrop
            c["zoom_restart"] = bool(report.get("zoom"))
            c["issues"] = None
            if quality_check:
                J.update(detail=f"Checking clip {i + 1} of {len(clips)}...")
                c["issues"] = inspect_clip(d / f"clip{i}.mp4", c, words, report, {
                    "captions": show_captions, "top_text": hooks[0], "top_x_pct": top_x_pct, "top_y_pct": report.get("hook_y", top_y_pct), "top_text_scale_pct": top_text_scale_pct,
                    "caption_x_pct": caption_x_pct, "caption_y_pct": caption_y_pct, "caption_scale_pct": caption_scale_pct, "fit_mode": fit_mode})
            if want_covers:
                add_covers(c, d, i, {"top_text": hooks[0], "top_text_scale_pct": top_text_scale_pct, "clip_filter": clip_filter, "top_text_color": top_text_color,
                                     "top_bg_enabled": top_bg_enabled, "top_bg_color": top_bg_color, "top_bg_opacity": top_bg_opacity}, report)
            report.pop("raw", None)
            c["duration"] = round(final_len, 1)
            c["score"] = r_score
            c["retention_score"] = r_score
            c["caption_pack"] = caption_pack
            c["variants"] = variants_list
            c["url"] = f"/files/{job}/clip{i}.mp4"
            c["logo_url"] = logo_url
            c["aspect_ratio"] = aspect_ratio
            c["fit_mode"] = fit_mode
            c["top_text"] = clip_top
            c["top_x_pct"] = top_x_pct
            c["top_y_pct"] = report.get("hook_y", top_y_pct)
            c["top_text_scale_pct"] = top_text_scale_pct
            c["caption_x_pct"] = caption_x_pct
            c["caption_y_pct"] = caption_y_pct
            c["caption_scale_pct"] = caption_scale_pct
            c["logo_x_pct"] = logo_x_pct
            c["logo_y_pct"] = logo_y_pct
            c["logo_scale_pct"] = logo_scale_pct
            c["clip_filter"] = clip_filter
            c["ver"] = int(time.time() * 1000)
            row = {"title": clip_top, "first": " ".join(clip_transcript.split()[:16]), "said": clip_transcript, "seconds": c["duration"], "opening": c.get("opening")}
            c["audience_score"] = audience_score(model, row)
            if c["audience_score"] is not None:
                c["score"] = c["retention_score"] = round(0.4 * r_score + 0.6 * c["audience_score"])
            remember_clip(job, c, clip_transcript)

        eta.done("render", len(clips) * v_count)
        dt4 = time.perf_counter() - t0
        set_step_timing(J, "Rendering clips", dt4, done=True)
        total = round(time.perf_counter() - job_start, 2)
        J["total_elapsed"] = total
        log(f"[JOB {job}] Step 4 finished in {dt4:.2f}s. Total time: {total:.2f}s.")

        J.update(
            status="Done",
            detail=f"All clips ready in {total:.2f}s (Transcribe: {dt2:.2f}s · Render: {dt4:.2f}s)",
            progress=100,
            clips=sorted(clips, key=lambda c: -c["score"]),
            learning={k: v for k, v in model.items() if not k.startswith("_")},
        )
    except JobCancelledError:
        terminate_job_procs(job)
        cleanup_job_dir(job)
        total = round(time.perf_counter() - job_start, 2)
        J["total_elapsed"] = total
        log(f"[JOB {job}] Cancelled by user after {total:.2f}s.")
        J.update(
            status="Cancelled",
            detail="Processing cancelled and temporary files removed.",
            error="",
        )
    except Exception as e:
        terminate_job_procs(job)
        cleanup_job_dir(job)
        total = round(time.perf_counter() - job_start, 2)
        J["total_elapsed"] = total
        log(f"[JOB {job}] ERROR after {total:.2f}s: {e}")
        J.update(status="Failed", detail=f"Processing failed ({total:.2f}s)", error=str(e))


def inspect_clip(path: Path, clip: dict, words, report: dict, kw: dict) -> list[dict]:
    try:
        report["lufs"] = loudness(path)
        return check_clip(clip, words, report, path, kw)
    except Exception as exc:
        log(f"[CHECK] Clip could not be checked: {exc}")
        return []
    finally:
        report.pop("raw", None)


def public_clip(c: dict) -> dict:
    return {k: v for k, v in c.items() if not k.startswith("_")}


def find_upload(upload_id: str) -> Path | None:
    if not re.fullmatch(r"[0-9a-f]{12}", upload_id or ""):
        return None
    return next(SOURCES.glob(f"{upload_id}.*"), None)


@app.post("/api/uploads")
async def prepare_upload(file: UploadFile = File(...)):
    """Store a video once. The same video added again uses the copy that is already there."""
    suffix = Path(file.filename or "").suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix):
        suffix = ".mp4"
    target = DATA / f"upload_{uuid.uuid4().hex[:12]}{suffix}"
    try:
        with open(target, "wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        try:
            duration, w, h = await run_in_threadpool(get_video_info, target)
            if duration <= 0:
                raise RuntimeError("no duration")
        except Exception:
            raise HTTPException(400, "This file could not be read as a video.")
        kept = await run_in_threadpool(keep_source, target)
    finally:
        _safe_delete_file(target)
    return {"upload_id": kept.stem, "duration": duration, "width": w, "height": h}


@app.get("/api/uploads/{upload_id}/frame")
def upload_frame(upload_id: str, t: float = 0.0):
    src = find_upload(upload_id)
    if src is None:
        raise HTTPException(404, "Unknown upload")
    r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(src.resolve()), "-frames:v", "1",
                        "-vf", "scale='min(1280,iw)':-2", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "4", "-"],
                       capture_output=True, timeout=60)
    if r.returncode or not r.stdout:
        raise HTTPException(422, "No picture at this time.")
    return Response(r.stdout, media_type="image/jpeg")


@app.post("/api/jobs")
async def create(
    url: str = Form(""),
    file: UploadFile | None = File(None),
    logo: UploadFile | None = File(None),
    logo_scale_pct: float = Form(35.0),
    logo_x_pct: float = Form(50.0),
    logo_y_pct: float = Form(86.0),
    top_x_pct: float = Form(50.0),
    top_y_pct: float = Form(17.0),
    top_text_scale_pct: float = Form(100.0),
    caption_x_pct: float = Form(50.0),
    caption_y_pct: float = Form(73.0),
    caption_scale_pct: float = Form(100.0),
    clip_filter: str = Form("none"),
    filter_strength: float = Form(50),
    strong_first: bool = Form(True),
    quality_check: bool = Form(True),
    caption_color: str = Form("#FFFFFF"),
    caption_highlight_color: str = Form("#FACC15"),
    caption_bg_enabled: bool = Form(True),
    caption_bg_color: str = Form("#000000"),
    caption_bg_opacity: float = Form(0.65),
    top_text_color: str = Form("#FFFFFF"),
    top_bg_enabled: bool = Form(True),
    top_bg_color: str = Form("#000000"),
    top_bg_opacity: float = Form(0.70),
    top_text_mode: str = Form("auto"),
    top_text: str = Form(""),
    custom_top_texts: str = Form("[]"),
    resolution: str = Form("1080p"),
    fps: str = Form("60"),
    clip_duration: int = Form(15),
    max_clips: int = Form(3),
    aspect_ratio: str = Form("9:16"),
    fit_mode: str = Form("crop"),
    moment_mode: str = Form("ollama"),
    enable_transcription: bool = Form(True),
    whisper_language: str = Form("auto"),
    whisper_vad: bool = Form(False),
    speech_names: str = Form(""),
    spread: bool = Form(True),
    paced_emphasis: bool = Form(True),
    smart_framing: bool = Form(True),
    clean_motion: bool = Form(True),
    retention_scoring: bool = Form(True),
    variant_count: int = Form(2),
    hook_style: str = Form("auto"),
    hook_source: str = Form("mix"),
    backdrop: str = Form("black"),
    backdrop_blur: int = Form(50),
    backdrop_dark: int = Form(38),
    premium_encode: bool = Form(True),
    audio_polish: bool = Form(True),
    trim_silence: bool = Form(True),
    loop_cut: bool = Form(False),
    split_top_x: str = Form(""),
    split_bottom_x: str = Form(""),
    hide_mode: str = Form("off"),
    hide_x_pct: float = Form(0.0),
    hide_y_pct: float = Form(80.0),
    hide_w_pct: float = Form(100.0),
    hide_h_pct: float = Form(18.0),
    upload_id: str = Form(""),
    source_name: str = Form(""),
    batch: str = Form(""),
    campaign: str = Form(""),
    bleep: bool = Form(False),
    covers: bool = Form(True),
    auto_place: bool = Form(True),
    ollama_model: str = Form(""),
    whisper_model: str = Form(""),
):
    uploaded = find_upload(upload_id) if upload_id else None
    if upload_id and uploaded is None:
        raise HTTPException(400, "The prepared video has expired. Choose the file again.")
    has_file = bool(uploaded or (file and file.filename))
    if not has_file and not url.startswith("http"):
        raise HTTPException(400, "Paste a video link or choose a file.")
    job = uuid.uuid4().hex[:8]
    d = DATA / job
    d.mkdir()
    name = Path(source_name or (file.filename if file and file.filename else "")).name
    if has_file and not uploaded:
        raw = d / ("source" + (Path(file.filename).suffix.lower() or ".mp4"))
        with open(raw, "wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        uploaded = await run_in_threadpool(keep_source, raw)

    logo_name = ""
    if logo and logo.filename:
        ext = Path(logo.filename).suffix.lower() or ".png"
        logo_name = "brand_logo" + ext
        with open(d / logo_name, "wb") as lf:
            while chunk := await logo.read(1 << 20):
                lf.write(chunk)

    try:
        parsed_custom = json.loads(custom_top_texts)
        if not isinstance(parsed_custom, list):
            parsed_custom = []
        parsed_custom = [str(x) for x in parsed_custom]
    except Exception:
        parsed_custom = []

    def _opt_float(raw_val: str) -> float | None:
        s = (raw_val or "").strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return None

    clean_moment_mode = moment_mode if moment_mode in {"fixed", "smart_local", "ollama", "whole"} else "ollama"
    filter_spec = clean_filter(clip_filter, filter_strength)
    clean_hook_style = hook_style if hook_style in HOOK_STYLE_GUIDES else "auto"
    clean_fit_mode = fit_mode if fit_mode in {"crop", "fit", "wide_crop", "podcast_split", "podcast_cut"} else "fit"

    JOBS[job] = {
        "status": "Queued",
        "detail": "Waiting in queue...",
        "progress": 0,
        "clips": [],
        "step_durations": {},
        "total_elapsed": 0.0,
        "_cancelled": False,
        "notices": [],
        "name": name or re.sub(r"^https?://(www\.)?", "", url)[:80],
        "made": time.time(),
        "batch": re.sub(r"\W", "", batch)[:24] or job,
        "campaign": load_campaigns().get(campaign),
        "_src": f"_sources/{uploaded.name}" if uploaded else "",
        "_bleep": bool(bleep),
        "_covers": bool(covers),
        "_auto_place": bool(auto_place),
        "_wanted_model": ollama_model.strip(),
        "_whisper": whisper_model if whisper_model in {"base", "small", "medium", "large-v3-turbo", "precise"} else "",
        "_names": speech_names[:300],
        "_spread": bool(spread),
    }
    _QUEUE.put(
        (job, (
            "" if has_file else url,
            resolution,
            fps,
            max(3, min(int(clip_duration), 300)),
            max(1, min(int(max_clips), 30)),
            aspect_ratio,
            clean_fit_mode,
            clean_moment_mode,
            enable_transcription,
            whisper_language,
            whisper_vad,
            top_text_mode,
            top_text,
            parsed_custom,
            logo_name,
            max(15.0, min(85.0, float(logo_scale_pct))),
            max(5.0, min(95.0, float(logo_x_pct))),
            max(5.0, min(95.0, float(logo_y_pct))),
            max(5.0, min(95.0, float(top_x_pct))),
            max(3.0, min(92.0, float(top_y_pct))),
            max(60.0, min(180.0, float(top_text_scale_pct))),
            max(5.0, min(95.0, float(caption_x_pct))),
            max(5.0, min(95.0, float(caption_y_pct))),
            max(60.0, min(180.0, float(caption_scale_pct))),
            filter_spec,
            "#" + _clean_hex(caption_color, "FFFFFF"),
            "#" + _clean_hex(caption_highlight_color, "FACC15"),
            bool(caption_bg_enabled),
            "#" + _clean_hex(caption_bg_color, "000000"),
            max(0.0, min(1.0, float(caption_bg_opacity))),
            "#" + _clean_hex(top_text_color, "FFFFFF"),
            bool(top_bg_enabled),
            "#" + _clean_hex(top_bg_color, "000000"),
            max(0.0, min(1.0, float(top_bg_opacity))),
            bool(paced_emphasis),
            bool(smart_framing),
            bool(clean_motion),
            bool(retention_scoring),
            max(1, min(3, int(variant_count))),
            clean_hook_style,
            hook_source if hook_source in HOOK_FROM else "mix",
            clean_backdrop(f"blur@{backdrop_blur}@{backdrop_dark}" if backdrop == "blur" else "black"),
            bool(premium_encode),
            bool(audio_polish),
            bool(trim_silence),
            bool(loop_cut),
            _opt_float(split_top_x),
            _opt_float(split_bottom_x),
            clean_hide_settings(hide_mode, hide_x_pct, hide_y_pct, hide_w_pct, hide_h_pct),
            bool(strong_first),
            bool(quality_check),
        ))
    )
    return {"id": job}


@app.post("/api/jobs/{job}/cancel")
def cancel_job(job: str):
    if job not in JOBS:
        raise HTTPException(404, "Unknown job")
    J = JOBS[job]
    J["_cancelled"] = True
    if J.get("status") == "Queued":
        # Still waiting: nothing to stop
        J.update(status="Cancelled", detail="Removed from the queue.")
        cleanup_job_dir(job)
        return {"ok": True, "id": job}
    if J.get("status") not in {"Done", "Failed", "Cancelled"}:
        J["status"] = "Cancelling"
        J["detail"] = "Stopping active process and cleaning up..."
    terminate_job_procs(job)
    return {"ok": True, "id": job}


@app.get("/api/jobs/{job}/clips/{clip_idx}/words")
def clip_words(job: str, clip_idx: int):
    """Transcript for the review, with some speech before and after the clip that can be added."""
    J = JOBS.get(job) or {}
    meta = J.get("_meta") or {}
    clip = next((c for c in J.get("clips", []) if c.get("index") == clip_idx), None)
    if clip is None:
        raise HTTPException(404, "Clip not found. It may have been deleted.")
    words = meta.get("words")
    if not words:
        raise HTTPException(400, "This clip has no transcript. Turn on transcription and create it again.")
    a, b = float(clip["start"]), float(clip["end"])
    edit = clip.get("edit")
    kept = set(edit["keep"]) if edit else {k for k, w in enumerate(words) if float(w["e"]) > a and float(w["s"]) < b and _tok(w) not in FILLERS}
    lo, hi = min([a, *(words[k]["s"] for k in kept)]) - 20, max([b, *(words[k]["e"] for k in kept)]) + 20
    text = (edit or {}).get("text", {})
    return {
        "source": "/files/" + src_path(job, meta).relative_to(DATA).as_posix(),
        "words": [{"i": k, "s": w["s"], "e": w["e"], "w": text.get(k, w["w"]).replace("{}", ""), "said": w["w"], "keep": k in kept}
                  for k, w in enumerate(words) if float(w["e"]) > lo and float(w["s"]) < hi],
    }


@app.post("/api/jobs/{job}/clips/{clip_idx}/loop")
def preview_loop(job: str, clip_idx: int, req: ClipEdit | None = None):
    """The loop this clip would get, so it can be heard in the review before rendering."""
    J = JOBS.get(job) or {}
    meta = J.get("_meta") or {}
    clip = next((c for c in J.get("clips", []) if c.get("index") == clip_idx), None)
    if clip is None or not meta.get("words"):
        raise HTTPException(404, "This clip has no transcript to build a loop from.")
    clip = dict(clip)
    if clip.get("_plain") and not clip.get("edit"):
        clip["start"], clip["end"] = clip["_plain"]
    edit = {"keep": req.keep, "text": req.text} if req else clip.get("edit")
    view, words = apply_edit(clip, meta["words"], edit)
    found = make_loop(src_path(job, meta), view, words, float(view["end"]) - float(view["start"]) + 6.0, None, keep_end=bool(edit))
    return {k: found.get(k) for k in ("ok", "text", "lead", "lead_text", "start", "end")}


@app.post("/api/jobs/{job}/clips/{clip_idx}/rerender")
def rerender_clip(job: str, clip_idx: int, req: RerenderRequest):
    if job not in JOBS:
        raise HTTPException(404, "Unknown job")
    J = JOBS[job]
    meta = J.get("_meta")
    if not meta:
        raise HTTPException(400, "Job metadata not ready yet.")

    target_clip = next((c for c in J.get("clips", []) if c.get("index") == clip_idx), None)
    if not target_clip:
        raise HTTPException(404, "Clip not found")

    # Colours and switches chosen for this clip stay with it for later changes
    own = target_clip.setdefault("_style", {})
    for key in ("caption_color", "caption_highlight_color", "caption_bg_enabled", "caption_bg_color", "caption_bg_opacity", "top_text_color",
                "top_bg_enabled", "top_bg_color", "top_bg_opacity", "paced_emphasis", "smart_framing", "clean_motion", "premium_encode", "audio_polish", "captions"):
        if getattr(req, key) is not None:
            own[key] = getattr(req, key)
    if req.hide_mode is not None:
        own["hide"] = clean_hide_settings(req.hide_mode, req.hide_x_pct or 0, req.hide_y_pct or 0, req.hide_w_pct or 100, req.hide_h_pct or 18)
    meta = {**meta, **own}
    d = DATA / job
    src = src_path(job, meta)
    os.utime(src)
    logo_path = (d / meta["logo_name"]) if meta.get("logo_name") else None
    new_text = (req.top_text or "").strip()

    tx = req.top_x_pct if req.top_x_pct is not None else target_clip.get("top_x_pct", 50.0)
    ty = req.top_y_pct if req.top_y_pct is not None else target_clip.get("top_y_pct", 17.0)
    tscale = req.top_text_scale_pct if req.top_text_scale_pct is not None else target_clip.get("top_text_scale_pct", meta.get("top_text_scale_pct", 100.0))
    cx = req.caption_x_pct if req.caption_x_pct is not None else target_clip.get("caption_x_pct", meta.get("caption_x_pct", 50.0))
    cy = req.caption_y_pct if req.caption_y_pct is not None else target_clip.get("caption_y_pct", meta.get("caption_y_pct", 73.0))
    cscale = req.caption_scale_pct if req.caption_scale_pct is not None else target_clip.get("caption_scale_pct", meta.get("caption_scale_pct", 100.0))
    lx = req.logo_x_pct if req.logo_x_pct is not None else target_clip.get("logo_x_pct", 50.0)
    ly = req.logo_y_pct if req.logo_y_pct is not None else target_clip.get("logo_y_pct", 86.0)
    lscale = req.logo_scale_pct if req.logo_scale_pct is not None else target_clip.get("logo_scale_pct", meta.get("logo_scale_pct", 35.0))
    c_filter = clean_filter(req.clip_filter, req.filter_strength) if req.clip_filter else target_clip.get("clip_filter", meta.get("clip_filter", "none"))
    cap_col = req.caption_color if req.caption_color else meta.get("caption_color", "#FFFFFF")
    cap_hi = req.caption_highlight_color if req.caption_highlight_color else meta.get("caption_highlight_color", "#FACC15")
    cap_bg_on = req.caption_bg_enabled if req.caption_bg_enabled is not None else meta.get("caption_bg_enabled", True)
    cap_bg_col = req.caption_bg_color if req.caption_bg_color else meta.get("caption_bg_color", "#000000")
    cap_bg_op = req.caption_bg_opacity if req.caption_bg_opacity is not None else meta.get("caption_bg_opacity", 0.65)
    top_col = req.top_text_color if req.top_text_color else meta.get("top_text_color", "#FFFFFF")
    top_bg_on = req.top_bg_enabled if req.top_bg_enabled is not None else meta.get("top_bg_enabled", True)
    top_bg_col = req.top_bg_color if req.top_bg_color else meta.get("top_bg_color", "#000000")
    top_bg_op = req.top_bg_opacity if req.top_bg_opacity is not None else meta.get("top_bg_opacity", 0.70)
    paced_on = req.paced_emphasis if req.paced_emphasis is not None else meta.get("paced_emphasis", True)
    framing_on = req.smart_framing if req.smart_framing is not None else meta.get("smart_framing", True)
    motion_on = req.clean_motion if req.clean_motion is not None else meta.get("clean_motion", True)
    prem_on = req.premium_encode if req.premium_encode is not None else meta.get("premium_encode", True)
    aud_on = req.audio_polish if req.audio_polish is not None else meta.get("audio_polish", True)
    stx = req.split_top_x if req.split_top_x is not None else meta.get("split_top_x")
    sbx = req.split_bottom_x if req.split_bottom_x is not None else meta.get("split_bottom_x")
    hide = meta.get("hide") or {}
    if req.hide_mode is not None:
        hide = clean_hide_settings(req.hide_mode, req.hide_x_pct or 0, req.hide_y_pct or 0,
                                   req.hide_w_pct or 100, req.hide_h_pct or 18)
    if req.fit_mode in {"crop", "fit", "wide_crop", "podcast_split", "podcast_cut"}:
        target_clip["fit_mode"] = req.fit_mode
    if req.backdrop is not None:
        target_clip["backdrop"] = clean_backdrop(req.backdrop)
    if req.opening in {"plain", "loop", "strong"}:
        if target_clip.get("_plain") and not target_clip.get("edit"):
            target_clip["start"], target_clip["end"] = target_clip["_plain"]
        target_clip.pop("_plain", None)
        target_clip["opening"] = req.opening
        target_clip["opening_note"] = ""
        if req.opening == "strong":
            target_clip["_teaser"] = target_clip.get("_teaser") or find_teaser(target_clip, meta.get("words") or [], None)
            if target_clip["_teaser"]:
                target_clip["opening_note"] = f"Opens on “{target_clip['_teaser']['text'].rstrip(' .,;:')}”."
            else:
                target_clip.update(opening="plain", opening_note="No later line is stronger than the opening, so the clip starts as before.")
    out_name = Path((req.variant_url or "").split("?")[0]).name
    if not re.fullmatch(rf"clip{clip_idx}(_v[23])?\.mp4", out_name):
        out_name = f"clip{clip_idx}.mp4"

    if req.edit is not None:
        # Corrected words stay on one line and at a sensible length
        fixed = {k: re.sub(r"\s+", " ", v).strip()[:80] for k, v in req.edit.text.items()}
        target_clip["edit"] = {"keep": sorted(set(req.edit.keep)), "text": {k: v for k, v in fixed.items() if v}}
    view, use_words = apply_edit(target_clip, meta.get("words"), target_clip.get("edit"))
    if target_clip.get("opening") == "loop" and (req.opening == "loop" or req.edit is not None or not target_clip.get("_loop")):
        # The words may have changed, so the loop is always built again from what is in the clip now
        edited = bool(target_clip.get("edit"))
        found = make_loop(src, view, use_words or [], float(view["end"]) - float(view["start"]) + 6.0, None, keep_end=edited)
        target_clip["opening_note"] = found["text"]
        if found["ok"]:
            target_clip.setdefault("_plain", (target_clip["start"], target_clip["end"]))
            apply_loop(view, found)
            apply_loop(target_clip, found)
        else:
            target_clip["opening"] = view["opening"] = "plain"
            target_clip.pop("_loop", None)
    # A new cut applies to every version of the clip; a text change only to the one on screen
    todo = [(out_name, new_text)]
    if req.edit is not None or req.all_versions:
        todo += [(Path(v["url"]).name, v.get("top_text") or "") for v in target_clip.get("variants") or [] if Path(v["url"]).name != out_name]

    t0 = time.perf_counter()
    covering = bool(meta.get("covers"))
    # A place chosen by hand is kept; otherwise the hook looks for a free place again, since its text may be longer now
    placing = bool(meta.get("auto_place", True)) and req.top_y_pct is None
    report: dict = {"covers": covering}
    checking = meta.get("quality_check", True)
    mode = target_clip.get("fit_mode") or meta["fit_mode"]
    try:
        for name, line in todo:
            final_len = render(
                src,
                d,
                clip_idx,
                view,
                use_words,
                resolution=meta["resolution"],
                fps=meta["fps"],
                aspect_ratio=meta["aspect_ratio"],
                fit_mode=mode,
                src_w=meta["src_w"],
                src_h=meta["src_h"],
                top_text=line,
                top_x_pct=tx,
                top_y_pct=ty,
                auto_place=placing and name == out_name,
                captions=meta.get("captions", True),
                backdrop=target_clip.get("backdrop") or meta.get("backdrop", "black"),
                top_text_scale_pct=tscale,
                caption_x_pct=cx,
                caption_y_pct=cy,
                caption_scale_pct=cscale,
                logo_path=logo_path,
                logo_x_pct=lx,
                logo_y_pct=ly,
                logo_scale_pct=lscale,
                clip_filter=c_filter,
                caption_color=cap_col,
                caption_highlight_color=cap_hi,
                caption_bg_enabled=cap_bg_on,
                caption_bg_color=cap_bg_col,
                caption_bg_opacity=cap_bg_op,
                top_text_color=top_col,
                top_bg_enabled=top_bg_on,
                top_bg_color=top_bg_col,
                top_bg_opacity=top_bg_op,
                paced_emphasis=paced_on,
                smart_framing=framing_on,
                clean_motion=motion_on,
                premium_encode=prem_on,
                audio_polish=aud_on,
                split_top_x=stx,
                split_bottom_x=sbx,
                out_filename=name,
                report=report if (checking or covering or placing) and name == out_name else None,
                **hide,
            )
            ty = report.get("hook_y", ty)
    except HTTPException:
        raise
    except Exception as exc:
        log(f"[JOB {job}] RERENDER ERROR on clip #{clip_idx}: {exc}")
        raise HTTPException(500, f"Re-render failed: {exc}")

    dt = round(time.perf_counter() - t0, 2)
    target_clip["duration"] = round(final_len, 1)
    for v in target_clip.get("variants") or []:
        if Path(v["url"]).name == out_name:
            v["top_text"] = new_text
    target_clip["top_text"] = new_text
    target_clip["top_x_pct"] = tx
    target_clip["top_y_pct"] = ty
    target_clip["top_text_scale_pct"] = tscale
    target_clip["caption_x_pct"] = cx
    target_clip["caption_y_pct"] = cy
    target_clip["caption_scale_pct"] = cscale
    target_clip["logo_x_pct"] = lx
    target_clip["logo_y_pct"] = ly
    target_clip["logo_scale_pct"] = lscale
    target_clip["clip_filter"] = c_filter
    spoken = " ".join(w["w"] for w in use_words or [] if not _skipped(w) and float(w["e"]) > view["start"] and float(w["s"]) < view["end"])
    target_clip["caption_pack"] = save_caption_pack_tmp(job, clip_idx, new_text, spoken, why=target_clip.get("why", ""))
    target_clip["zoom_restart"] = bool(report.get("zoom"))
    if checking:
        target_clip["issues"] = inspect_clip(d / out_name, view, use_words, report, {
            "captions": meta.get("captions", True), "top_text": new_text, "top_x_pct": tx, "top_y_pct": ty, "top_text_scale_pct": tscale, "caption_x_pct": cx, "caption_y_pct": cy,
            "caption_scale_pct": cscale, "fit_mode": mode})
    if covering:
        add_covers(target_clip, d, clip_idx, {"top_text": new_text, "top_text_scale_pct": tscale, "clip_filter": c_filter, "top_text_color": top_col,
                                              "top_bg_enabled": top_bg_on, "top_bg_color": top_bg_col, "top_bg_opacity": top_bg_op}, report)
    report.pop("raw", None)
    remember_clip(job, target_clip, spoken)
    target_clip["ver"] = int(time.time() * 1000)
    save_job(job)
    log(f"[JOB {job}] Re-rendered clip #{clip_idx} in {dt:.2f}s")
    shown = next(c for c in public_job(job, J)["clips"] if c["index"] == clip_idx)
    return {"ok": True, "clip": shown, "elapsed": dt}


@app.post("/api/jobs/{job}/clips/{clip_idx}/hooks")
def new_hooks(job: str, clip_idx: int):
    """Fresh hook ideas for one clip, to choose from."""
    J, clip = _find_clip(job, clip_idx)
    meta = J.get("_meta") or {}
    if not meta.get("words"):
        raise HTTPException(400, "This clip has no transcript, so the AI cannot suggest hooks.")
    view, words = apply_edit(clip, meta["words"], clip.get("edit"))
    J.pop("_ai", None)
    try:
        ideas = hook_ideas(view, words, meta.get("hook_style", "auto"), job, meta.get("hook_source", "mix"), fresh=True)
    except (OllamaUnavailable, ValueError) as exc:
        raise HTTPException(503, f"The AI did not answer: {exc}")
    lines = clip_sentences(view, words)
    said, topic = " ".join(lines), video_topic(job)
    have = {x["text"].lower() for x in ideas}
    ideas += [] if ideas else sorted((x for x in heard_hooks(lines, topic, said) if x["text"].lower() not in have), key=lambda x: -hook_rank(x, topic, said))[:3]
    ideas = [x for x in ideas if x["text"].lower() != (clip.get("top_text") or "").lower()][:6]
    if not ideas:
        raise HTTPException(503, "None of the ideas matched what is said in the clip. Try again.")
    clip.setdefault("hook_src", {}).update({x["text"]: x["from"] for x in ideas})
    save_job(job)
    return {"hooks": [{"text": x["text"], "from": x["from"]} for x in ideas]}


class FixRequest(BaseModel):
    ids: list[str]
    variant_url: str | None = None


@app.post("/api/jobs/{job}/clips/{clip_idx}/fix")
def fix_clip(job: str, clip_idx: int, req: FixRequest):
    """Apply the corrections proposed by the quality check, then render every version of the clip again."""
    J = JOBS.get(job) or {}
    clip = next((c for c in J.get("clips", []) if c.get("index") == clip_idx), None)
    if clip is None:
        raise HTTPException(404, "Clip not found. It may have been deleted.")
    words = (J.get("_meta") or {}).get("words")
    name = Path((req.variant_url or clip["url"]).split("?")[0]).name
    line = next((v.get("top_text") or "" for v in clip.get("variants") or [] if Path(v["url"]).name == name), clip.get("top_text") or "")
    order = RerenderRequest(top_text=line, variant_url=req.variant_url, all_versions=True)
    todo = [p for p in clip.get("issues") or [] if p["id"] in req.ids and p["fix"]]
    if not todo:
        raise HTTPException(400, "There is nothing to fix.")
    for p in todo:
        change = p["change"]
        for key in ("fit_mode", "top_y_pct", "caption_y_pct", "top_text_scale_pct", "caption_scale_pct"):
            if key in change:
                setattr(order, key, change[key])
        if "drops" in change:
            clip["drops"] = [*(clip.get("drops") or []), *change["drops"]]
        if "gain" in change:
            clip["gain"] = change["gain"]
        if "last" in change and words:
            last = change["last"]
            if clip.get("edit"):
                keep = clip["edit"]["keep"]
                clip["edit"]["keep"] = [k for k in keep if k <= last] + list(range(max(keep) + 1, last + 1))
            else:
                clip["end"] = _tail_out(words, last, float(words[last]["e"]) + MAX_PAD)
    return rerender_clip(job, clip_idx, order)


# ---------------------------------------------------------------- results
class ResultRequest(BaseModel):
    views: int | None = None
    watch: float | None = None


def results_view() -> dict:
    rows = load_results()
    listed = sorted(({"id": k, **{q: r.get(q) for q in ("title", "made", "seconds", "views", "watch", "opening", "url")}} for k, r in rows.items()),
                    key=lambda r: -(r["made"] or 0))
    for r in listed:
        if not (r["url"] and (DATA / r["url"].removeprefix("/files/")).is_file()):
            r["url"] = None
    return {"rows": listed[:200], **{k: v for k, v in learn().items() if not k.startswith("_")}}


@app.get("/api/results")
def get_results():
    return results_view()


@app.post("/api/results/{clip_id}")
def set_result(clip_id: str, req: ResultRequest):
    if (req.views is not None and not 0 <= req.views <= 10**11) or (req.watch is not None and not 0 <= req.watch <= 3600):
        raise HTTPException(400, "These numbers do not look right.")
    with _RESULTS_LOCK:
        rows = load_results()
        if clip_id not in rows:
            raise HTTPException(404, "This clip is not in your list any more.")
        rows[clip_id].update(views=req.views, watch=req.watch, noted=time.time())
        save_results(rows)
    return results_view()


# ---------------------------------------------------------------- filter preview
_STILLS: dict[str, bytes] = {}


@app.post("/api/still")
async def keep_still(request: Request):
    """One picture of the video, so filters can be tried on it with FFmpeg itself."""
    body = await request.body()
    if not body.startswith(b"\xff\xd8") or len(body) > 6_000_000:
        raise HTTPException(400, "Send a JPEG picture.")
    key = uuid.uuid4().hex[:12]
    _STILLS[key] = body
    while len(_STILLS) > 12:
        _STILLS.pop(next(iter(_STILLS)))
    return {"id": key}


@app.get("/api/still/{key}")
def filtered_still(key: str, f: str = "none", w: int = 0):
    body = _STILLS.get(key)
    if body is None:
        raise HTTPException(404, "This picture has expired.")
    size = f"scale={max(64, min(1280, w)) // 2 * 2}:-2" if w else "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    # Same colour format as the finished clip while the filter runs
    chain = f"{size}:out_range=tv:out_color_matrix=bt709:flags=bicubic+accurate_rnd+full_chroma_int,format=yuv420p,setparams=colorspace=bt709:range=tv"
    mix = filter_chain(f)
    r = subprocess.run(["ffmpeg", "-v", "error", "-f", "mjpeg", "-i", "-", "-vf",
                        f"{chain}{',' + mix if mix else ''},scale=in_color_matrix=bt709:out_color_matrix=bt601:in_range=tv:out_range=pc:flags=bicubic+accurate_rnd,format=yuvj420p",
                        "-frames:v", "1", "-f", "image2pipe", "-c:v", "mjpeg", "-q:v", "2", "-"], input=body, capture_output=True, timeout=30)
    if r.returncode or not r.stdout:
        raise HTTPException(500, "The filter preview failed.")
    return Response(r.stdout, media_type="image/jpeg", headers={"Cache-Control": "max-age=600"})


def _resolve_clip_mp4(job: str, d: Path, clip: dict, c_idx: int, selected_url: str | None) -> tuple[Path | None, str]:
    allowed_names = {f"clip{c_idx}.mp4"}
    for v in clip.get("variants") or []:
        v_url = str(v.get("url") or "")
        if v_url.startswith(f"/files/{job}/"):
            allowed_names.add(Path(v_url.split("?", 1)[0]).name)

    chosen_name = f"clip{c_idx}.mp4"
    v_label = ""
    if selected_url and selected_url.startswith(f"/files/{job}/"):
        candidate_name = Path(selected_url.split("?", 1)[0]).name
        if candidate_name in allowed_names:
            chosen_name = candidate_name
            m = re.search(r"_v(\d+)\.mp4$", chosen_name)
            if m:
                v_label = f"-v{m.group(1)}"

    mp4_file = d / chosen_name
    if not mp4_file.exists():
        mp4_file = d / f"clip{c_idx}.mp4"
        v_label = ""
    if not mp4_file.exists():
        return None, ""
    return mp4_file, f"rodwell-clip-{c_idx + 1}{v_label}.mp4"


@app.get("/api/ai")
def ai_status():
    return {**ollama_status(), "tracking": bool(body_nets()), "whisper": os.getenv("WHISPER_MODEL", "small"), "speech": speech_view()}


@app.get("/api/speed")
def get_speed():
    """How fast this computer was in earlier jobs, for the estimate before a new one."""
    return Eta().saved


@app.get("/api/speech")
def get_speech():
    return speech_view()


@app.post("/api/speech")
def start_speech():
    with _SPEECH_LOCK:
        if not speech_ready() and not _SPEECH["state"]:
            _SPEECH.update(state="Downloading", percent=0, error="")
            threading.Thread(target=install_speech, daemon=True).start()
    return speech_view()


@app.get("/api/jobs/{job}")
def status(job: str):
    if job not in JOBS:
        raise HTTPException(404, "Unknown job")
    J = JOBS[job]
    out = {k: v for k, v in J.items() if not k.startswith("_")}
    out["clips"] = public_job(job, J)["clips"] if J["status"] == "Done" else []
    eta = J.get("_eta")
    if eta and J["status"] not in {"Queued", "Done", "Failed", "Cancelled"}:
        left, sure = eta.left()
        now = time.time()
        out.update(progress=eta.percent(), total_elapsed=round(now - eta.t0, 1), step_elapsed=round(now - eta.step_t0, 1),
                   eta_seconds=round(left) if sure and eta.ready else None)
    return out


@app.get("/")
def read_index():
    return FileResponse(Path("static/index.html").resolve())


# Left by a studio closed in the middle of something
for _old in [*DATA.glob("kit_*.zip"), *DATA.glob("upload_*"), *DATA.glob("*/*.raw"), *DATA.glob("*/tight_*.mkv")]:
    _safe_delete_file(_old)
load_jobs()
threading.Thread(target=_worker, daemon=True).start()

app.mount("/files", StaticFiles(directory=DATA), name="files")
app.mount("/static", StaticFiles(directory="static"), name="static")