"""FaceLight console — a local web UI on top of the pipeline.

    python -m src.ui            # then open http://127.0.0.1:5000
    python -m src.ui --port 5050 --no-browser

Tabs
----
  Live      replay recorded frames (no camera needed) or run on the webcam; shows
            the face crop, the app prediction, the confidence-gated reconstruction
            next to the actual screen, and a timeline of predicted vs actual app.
  Data      browse the paired face/screen samples, relabel them, exclude them, or
            restore excluded ones (files are moved, never deleted).
  Pipeline  run capture / train / evaluate / gallery and watch the log.
  Results   metrics, confusion matrix, training curve, figures.

Everything is served on 127.0.0.1 only: webcam frames and face crops never leave
this machine.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, abort, jsonify, request, send_file

from . import winfocus
from .config import ROOT, load_config
from .dataset import split_samples

UI_TITLE = "FaceLight console"          # also the browser tab title; capture ignores it
STATIC = Path(__file__).resolve().parent / "ui_static"
NAME_RE = re.compile(r"^[\w\-]+$")
SMOOTH_K = 5

app = Flask(__name__, static_folder=None)


def _jpg(img_bgr, q=85) -> bytes:
    return cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()


def _png(img_bgr) -> bytes:
    return cv2.imencode(".png", img_bgr)[1].tobytes()


# --------------------------------------------------------------------------
# model (reloaded automatically when outputs/models/model.pt changes)
# --------------------------------------------------------------------------
class EngineBox:
    def __init__(self):
        self._eng = None
        self._mtime = None
        self._lock = threading.Lock()

    def get(self):
        cfg = load_config()
        path = cfg.models_dir / "model.pt"
        if not path.exists():
            return None
        with self._lock:
            m = path.stat().st_mtime
            if self._eng is None or m != self._mtime:
                from .reconstruct import ReconEngine
                self._eng = ReconEngine(cfg)
                self._mtime = m
            return self._eng

    def info(self):
        cfg = load_config()
        path = cfg.models_dir / "model.pt"
        if not path.exists():
            return dict(trained=False)
        eng = self.get()
        return dict(trained=True, labels=eng.labels,
                    trained_at=datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
                    references={lab: len(v) for lab, v in eng.refs.items()},
                    tau=eng.tau, margin_min=eng.margin_min)


ENGINE = EngineBox()


# --------------------------------------------------------------------------
# live / replay worker
# --------------------------------------------------------------------------
class LiveWorker:
    MAX_TICKS = 1200

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.stop_flag = threading.Event()
        self.running = False
        self.mode = None
        self.error = None
        self.note = None
        self.run_id = 0
        self.ticks: deque[dict] = deque(maxlen=self.MAX_TICKS)
        self.images: dict[int, dict[str, bytes]] = {}
        self.total = None            # replay: number of frames in the run

    # -- control ----------------------------------------------------------
    def start(self, mode: str, fps: float):
        self.stop()
        if mode == "webcam" and JOBS.running_name() == "capture":
            raise RuntimeError("A recording is using the camera. Stop it first.")
        if ENGINE.get() is None:
            raise RuntimeError("No trained model yet. Train one in the Pipeline tab.")
        with self.lock:
            self.run_id += 1
            self.ticks.clear(); self.images.clear()
            self.mode, self.error, self.note, self.total = mode, None, None, None
            self.stop_flag.clear()
            self.running = True
        target = self._run_webcam if mode == "webcam" else self._run_replay
        self.thread = threading.Thread(target=self._guard, args=(target, mode, fps), daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag.set()
        t = self.thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=5)
        self.running = False

    def _guard(self, target, mode, fps):
        try:
            target(mode, fps)
        except Exception as e:                      # surface the reason in the UI
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.running = False

    # -- one inference step ------------------------------------------------
    def _push(self, eng, face_bgr, screen_thumb_bgr, truth, truth_note, stem=None):
        probs, mean_rgb, thumb = eng.predict(face_bgr)
        dec = eng.reconstruct(probs=probs, mean_rgb=mean_rgb, thumb=thumb)
        with self.lock:
            recent = [t["probs"] for t in list(self.ticks)[-(SMOOTH_K - 1):]] + [probs.tolist()]
            smooth = np.mean(np.array(recent), axis=0)
            i = (self.ticks[-1]["i"] + 1) if self.ticks else 0
            tick = dict(i=i, t=datetime.now().strftime("%H:%M:%S"), stem=stem,
                        truth=truth, truth_note=truth_note,
                        probs=[float(p) for p in probs], pred=dec["app"],
                        conf=float(dec["conf"]), margin=float(dec["margin"]), gate=dec["mode"],
                        smooth_pred=eng.labels[int(np.argmax(smooth))])
            if len(self.ticks) == self.ticks.maxlen:
                self.images.pop(self.ticks[0]["i"], None)
            self.ticks.append(tick)
            self.images[i] = dict(
                face=_jpg(face_bgr, 90),
                recon=_jpg(dec["image"], 85),
                screen=_png(screen_thumb_bgr) if screen_thumb_bgr is not None else b"")

    # -- sources -----------------------------------------------------------
    def _run_replay(self, mode, fps):
        cfg = load_config()
        eng = ENGINE.get()
        tr, va = split_samples(cfg)
        samples = va if mode == "replay_heldout" else tr + va
        samples = sorted(samples, key=lambda s: s.face_path.stem)
        self.total = len(samples)
        if not samples:
            raise RuntimeError("No recorded frames found. Record a session first.")
        self.note = ("Held-out frames: the last 20% of each app, never seen in training."
                     if mode == "replay_heldout" else
                     "All frames. Most of these were used for training, so accuracy here is inflated.")
        dt = 1.0 / max(fps, 0.2)
        for s in samples:
            if self.stop_flag.is_set():
                break
            t0 = time.time()
            face = cv2.imread(str(s.face_path))
            scr = cv2.imread(str(s.screen_path))
            if face is None:
                continue
            self._push(eng, face, scr, cfg.labels[s.label_idx], None, stem=s.face_path.stem)
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def _run_webcam(self, mode, fps):
        import mss
        from .faces import FaceCropper
        cfg = load_config()
        eng = ENGINE.get()
        g = cfg.get
        cap = cv2.VideoCapture(int(g("capture", "camera_index", default=0)), cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(g("capture", "frame_width", default=1280)))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(g("capture", "frame_height", default=720)))
        if not cap.isOpened():
            raise RuntimeError("Could not open the camera (is another program using it?).")
        cropper = FaceCropper(detector=g("preprocess", "detector", default="auto"),
                              size=int(g("preprocess", "face_size", default=128)),
                              margin=float(g("preprocess", "margin", default=0.25)))
        thumb = int(g("capture", "screen_thumb", default=32))
        mon_i = int(g("capture", "monitor", default=1))
        self.note = ("Webcam. While this page is in front, the screen shows this page, so use "
                     "your apps and come back to read the timeline.")
        dt = 1.0 / max(fps, 0.2)
        next_t = time.time() + float(g("capture", "warmup_seconds", default=2))
        try:
            with mss.mss() as sct:
                mon = sct.monitors[mon_i if mon_i < len(sct.monitors) else 1]
                while not self.stop_flag.is_set():
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError("Camera read failed.")
                    if time.time() < next_t:
                        continue
                    next_t += dt
                    face = cropper.crop(frame)
                    if face is None:
                        continue
                    title = winfocus.foreground_title()
                    if UI_TITLE.lower() in title.lower():
                        truth, note = None, "this page"
                    else:
                        truth = winfocus.match_label(title, cfg.apps)
                        note = None if truth else "another window"
                    raw = cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)
                    scr = cv2.resize(raw, (thumb, thumb), interpolation=cv2.INTER_AREA)
                    self._push(eng, face, scr, truth, note)
        finally:
            cap.release()
            cropper.close()

    # -- read side ---------------------------------------------------------
    def state(self, since: int):
        with self.lock:
            ticks = list(self.ticks)
        scored = [t for t in ticks if t["truth"]]
        def acc(key):
            return (sum(t[key] == t["truth"] for t in scored) / len(scored)) if scored else None
        stats = dict(frames=len(ticks), scored=len(scored), acc_raw=acc("pred"),
                     acc_smooth=acc("smooth_pred"),
                     confident_share=(sum(t["gate"] == "render" for t in ticks) / len(ticks)) if ticks else None)
        return dict(running=self.running, mode=self.mode, error=self.error, note=self.note,
                    run_id=self.run_id, total=self.total, stats=stats,
                    ticks=[t for t in ticks if t["i"] > since])


LIVE = LiveWorker()


# --------------------------------------------------------------------------
# pipeline jobs (one at a time)
# --------------------------------------------------------------------------
class Jobs:
    COMMANDS = {
        "capture": lambda p: ["-m", "src.capture", "--seconds", str(int(p.get("seconds", 360))), "--no-preview"],
        "train": lambda p: ["-m", "src.train"],
        "evaluate": lambda p: ["-m", "src.evaluate"],
        "gallery": lambda p: ["-m", "src.reconstruct", "--gallery"],
    }

    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.name = None
        self.started = None
        self.log: deque[str] = deque(maxlen=600)
        self.returncode = None

    def running_name(self):
        return self.name if (self.proc is not None and self.proc.poll() is None) else None

    def start(self, name: str, params: dict):
        if name not in self.COMMANDS:
            raise RuntimeError(f"Unknown step: {name}")
        if self.running_name():
            raise RuntimeError(f"'{self.name}' is still running.")
        if name == "capture":
            if LIVE.running and LIVE.mode == "webcam":
                raise RuntimeError("The Live tab is using the camera. Stop it first.")
            secs = int(params.get("seconds", 360))
            if not 10 <= secs <= 3600:
                raise RuntimeError("Recording length must be between 10 and 3600 seconds.")
        args = [sys.executable, "-u", *self.COMMANDS[name](params)]
        self.log.clear()
        self.log.append("$ python " + " ".join(args[2:]))
        self.name, self.started, self.returncode = name, time.time(), None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(args, cwd=str(ROOT), stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", creationflags=flags)
        threading.Thread(target=self._pump, args=(self.proc,), daemon=True).start()

    def _pump(self, proc):
        for line in proc.stdout:
            self.log.append(line.rstrip("\n"))
        proc.wait()
        self.returncode = proc.returncode
        self.log.append(f"[finished with exit code {proc.returncode}]")

    def stop(self):
        if self.running_name():
            self.proc.terminate()

    def state(self):
        return dict(name=self.name, running=bool(self.running_name()), returncode=self.returncode,
                    elapsed=(time.time() - self.started) if self.started else None,
                    log=list(self.log))


JOBS = Jobs()


# --------------------------------------------------------------------------
# dataset helpers
# --------------------------------------------------------------------------
def _bin_roots(cfg, bin_name: str):
    """'active' = the dataset; anything else = data/excluded/<bin_name>."""
    if bin_name == "active":
        return cfg.frames_dir, cfg.screens_dir
    if not NAME_RE.match(bin_name):
        abort(400, "bad bin name")
    base = cfg.frames_dir.parent / "excluded" / bin_name
    return base / "frames", base / "screens"


def _bins(cfg) -> list[str]:
    ex = cfg.frames_dir.parent / "excluded"
    return ["active"] + (sorted(d.name for d in ex.iterdir() if d.is_dir()) if ex.exists() else [])


def _stems(cfg, bin_name: str, label: str) -> list[str]:
    fr, sc = _bin_roots(cfg, bin_name)
    d = fr / label
    if not d.exists():
        return []
    return sorted(p.stem for p in d.glob("*.png") if (sc / label / p.name).exists())


def _counts(cfg):
    return {b: {lab: len(_stems(cfg, b, lab)) for lab in cfg.labels} for b in _bins(cfg)}


def _check_label(cfg, label):
    if label not in cfg.labels:
        abort(400, "unknown label")


# --------------------------------------------------------------------------
# routes
# --------------------------------------------------------------------------
@app.get("/")
def index():
    return send_file(STATIC / "index.html")


@app.get("/api/info")
def api_info():
    cfg = load_config()
    return jsonify(title=UI_TITLE, labels=cfg.labels, model=ENGINE.info(), smooth_k=SMOOTH_K)


# ---- live ----
@app.post("/api/live/start")
def live_start():
    body = request.get_json(force=True, silent=True) or {}
    mode = body.get("mode", "replay_heldout")
    if mode not in ("replay_heldout", "replay_all", "webcam"):
        abort(400, "bad mode")
    try:
        LIVE.start(mode, float(body.get("fps", 4)))
    except RuntimeError as e:
        return jsonify(ok=False, error=str(e)), 409
    return jsonify(ok=True)


@app.post("/api/live/stop")
def live_stop():
    LIVE.stop()
    return jsonify(ok=True)


@app.get("/api/live/state")
def live_state():
    return jsonify(LIVE.state(int(request.args.get("since", -1))))


@app.get("/api/live/img/<int:i>/<kind>")
def live_img(i, kind):
    kind = kind.split(".")[0]
    data = LIVE.images.get(i, {}).get(kind)
    if not data:
        abort(404)
    return Response(data, mimetype="image/png" if kind == "screen" else "image/jpeg",
                    headers={"Cache-Control": "max-age=3600"})


# ---- data ----
@app.get("/api/data")
def data_summary():
    cfg = load_config()
    return jsonify(labels=cfg.labels, bins=_bins(cfg), counts=_counts(cfg))


@app.get("/api/data/items")
def data_items():
    cfg = load_config()
    label = request.args.get("label", cfg.labels[0]); _check_label(cfg, label)
    stems = _stems(cfg, request.args.get("bin", "active"), label)
    off = max(0, int(request.args.get("offset", 0))); lim = min(400, int(request.args.get("limit", 120)))
    return jsonify(total=len(stems), offset=off, items=stems[off:off + lim])


@app.get("/img/<bin_name>/<kind>/<label>/<stem>.png")
def data_img(bin_name, kind, label, stem):
    cfg = load_config()
    _check_label(cfg, label)
    if kind not in ("frames", "screens") or not NAME_RE.match(stem):
        abort(400)
    fr, sc = _bin_roots(cfg, bin_name)
    p = (fr if kind == "frames" else sc) / label / f"{stem}.png"
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/png", max_age=3600)


@app.post("/api/data/move")
def data_move():
    """Move face+screen pairs between labels and/or bins. Never deletes anything."""
    cfg = load_config()
    b = request.get_json(force=True, silent=True) or {}
    src_bin, dst_bin = b.get("from_bin", "active"), b.get("to_bin", "active")
    src_lab, dst_lab = b.get("from_label"), b.get("to_label")
    _check_label(cfg, src_lab); _check_label(cfg, dst_lab)
    stems = [s for s in b.get("stems", []) if isinstance(s, str) and NAME_RE.match(s)]
    if (src_bin, src_lab) == (dst_bin, dst_lab):
        return jsonify(ok=False, error="Source and destination are the same."), 400
    if JOBS.running_name() in ("capture", "train"):
        return jsonify(ok=False, error=f"'{JOBS.running_name()}' is running; wait for it to finish."), 409
    sfr, ssc = _bin_roots(cfg, src_bin)
    dfr, dsc = _bin_roots(cfg, dst_bin)
    moved, skipped = 0, []
    for stem in stems:
        pairs = [(sfr / src_lab / f"{stem}.png", dfr / dst_lab / f"{stem}.png"),
                 (ssc / src_lab / f"{stem}.png", dsc / dst_lab / f"{stem}.png")]
        if not all(s.exists() for s, _ in pairs) or any(d.exists() for _, d in pairs):
            skipped.append(stem)
            continue
        for s, d in pairs:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d))
        moved += 1
    return jsonify(ok=True, moved=moved, skipped=skipped, counts=_counts(cfg), bins=_bins(cfg))


# ---- pipeline ----
@app.post("/api/job/start")
def job_start():
    b = request.get_json(force=True, silent=True) or {}
    try:
        JOBS.start(b.get("name", ""), b)
    except RuntimeError as e:
        return jsonify(ok=False, error=str(e)), 409
    return jsonify(ok=True)


@app.post("/api/job/stop")
def job_stop():
    JOBS.stop()
    return jsonify(ok=True)


@app.get("/api/job")
def job_state():
    return jsonify(JOBS.state())


# ---- results ----
def _read_json(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@app.get("/api/results")
def results():
    cfg = load_config()
    figs = sorted(p.name for p in cfg.figures_dir.glob("*.png")) if cfg.figures_dir.exists() else []
    ft_dir = ROOT / "outputs" / "facetell"
    facetell = {p.stem: _read_json(p) for p in sorted(ft_dir.glob("*.json"))} if ft_dir.exists() else {}
    return jsonify(metrics=_read_json(cfg.figures_dir / "metrics.json"),
                   history=_read_json(cfg.models_dir / "history.json"),
                   figures=figs, facetell=facetell, model=ENGINE.info())


@app.get("/fig/<name>")
def fig(name):
    cfg = load_config()
    if not re.match(r"^[\w\-]+\.png$", name):
        abort(400)
    p = cfg.figures_dir / name
    if not p.exists():
        abort(404)
    return send_file(p, mimetype="image/png", max_age=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    print(f"[ui] {UI_TITLE} -> {url}   (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
