"""Real-time pick counter in your browser.
   python live_app.py            then open http://127.0.0.1:5000
   python live_app.py --host 0.0.0.0    also lets phones on the same Wi-Fi watch"""
import argparse, csv, hmac, json, os, threading, time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory

from count_video import ITEM_CLASSES, detect, draw, is_cut, thumbnail
from counter import ItemCounter, Settings

HERE = Path(__file__).resolve().parent
CLOUD = bool(os.environ.get("RENDER"))      # Render sets this. Videos only, and a password is needed.
PASSWORD = os.environ.get("APP_PASSWORD", "")
if CLOUD and len(PASSWORD) < 8:
    raise SystemExit("Set APP_PASSWORD (at least 8 characters) in the Render dashboard, under Environment.")
FRAME_STEP = 2 if CLOUD else 1           # small servers check every second frame
MODEL_TYPE = "*.onnx" if CLOUD else "*.pt"
MODELS, LOGS, CLIPS, UPLOADS = (HERE / n for n in ("cloud_models" if CLOUD else "models", "logs", "recordings", "uploads"))
for d in (LOGS, CLIPS, UPLOADS):
    d.mkdir(exist_ok=True)
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


def open_camera(source):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 60)
    else:
        cap = cv2.VideoCapture(source)
    return cap


def pick_device(model):
    """Time each processor this computer has and use the quickest."""
    import torch
    names = ["cpu"]
    if torch.cuda.is_available():
        names.append("cuda")
    if torch.backends.mps.is_available():
        names.append("mps")
    test, best = np.zeros((640, 480, 3), np.uint8), ("cpu", 1e9)
    for name in names if len(names) > 1 else []:
        try:
            for _ in range(3):
                model.predict(test, imgsz=480, device=name, verbose=False)
            t = time.monotonic()
            for _ in range(5):
                model.predict(test, imgsz=480, device=name, verbose=False)
            if time.monotonic() - t < best[1]:
                best = (name, time.monotonic() - t)
        except Exception as e:
            print(f"{name} cannot be used: {e}")
    return best[0]


class Camera:
    """Reads in its own thread and keeps only the newest frame, so the count never lags."""

    def __init__(self, source, on_frame):
        self.source, self.on_frame = source, on_frame
        self.lock, self.new = threading.Lock(), threading.Event()
        self.frame, self.stamp, self.seq = None, 0.0, 0
        self.running, self.connected, self.failed = True, False, False
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            cap = open_camera(self.source)
            while self.running and cap.isOpened():
                ok, img = cap.read()
                if not ok:
                    break
                with self.lock:
                    self.frame, self.stamp = img, time.monotonic()
                    self.seq += 1
                self.connected, self.failed = True, False
                self.on_frame(img)
                self.new.set()
            cap.release()
            self.connected = False
            if self.running:
                self.failed = True
                time.sleep(2)  # then try to reconnect

    def latest(self, timeout=0.5):
        if not self.new.wait(timeout):
            return None
        with self.lock:
            self.new.clear()
            return self.frame.copy(), self.stamp, self.seq

    def stop(self):
        self.running = False
        self.thread.join(3)


class Recorder:
    """Saves the plain camera picture, for training later."""

    def __init__(self):
        self.lock, self.on, self.writer, self.times, self.first = threading.Lock(), False, None, [], []
        self.path = None

    def start(self):
        with self.lock:
            self.on, self.writer, self.first = True, None, []
            self.path = CLIPS / f"{datetime.now():%Y%m%d_%H%M%S}.mp4"

    def add(self, img):
        with self.lock:
            if not self.on:
                return
            if self.writer is None:  # measure the camera's real frame rate first
                self.first.append((time.monotonic(), img.copy()))
                span = self.first[-1][0] - self.first[0][0]
                if span < 1:
                    return
                self._open((len(self.first) - 1) / span)
            else:
                self.writer.write(img)

    def _open(self, fps):
        h, w = self.first[0][1].shape[:2]
        self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for _, f in self.first:
            self.writer.write(f)
        self.first = []

    def stop(self):
        with self.lock:
            if self.on and self.writer is None and len(self.first) > 1:
                self._open((len(self.first) - 1) / max(self.first[-1][0] - self.first[0][0], .01))
            if self.writer:
                self.writer.release()
            self.on, self.writer = False, None


class Engine:
    NOMINAL = 30  # live time is converted to this many steps per second

    def __init__(self):
        self.lock = threading.RLock()
        self.jpeg, self.jpeg_id = None, 0
        self.thread, self.running = None, False
        self.recorder = Recorder()
        self.status, self.message, self.mode = "stopped", "", "live"
        self.fps = self.delay_ms = self.skipped = self.progress = 0
        self.counter, self.logged, self.log = None, 0, None
        self.device, self.viewers = "cpu", 0
        self.clear()

    def clear(self):
        """Forget the counts on screen. The log files stay."""
        self.records, self.next_id, self.step_s = [], 1, 0.0
        self.recent = deque(maxlen=45)      # small copies of the last frames, for photos
        self.small = self.dets = self.last_small = None
        self.rested = self.frames = 0

    # ---- control -------------------------------------------------------
    def start(self, source, model, mode):
        self.stop()
        with self.lock:
            self.mode = mode
            self.counter, self.log, self.message = None, None, ""
            self.fps = self.delay_ms = self.skipped = self.progress = 0
            self.jpeg, self.running, self.status = None, True, "starting"
            self.clear()
        self.thread = threading.Thread(target=self._run, args=(source, MODELS / model), daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(15)
        self.recorder.stop()
        with self.lock:
            self._finish()
            if self.status != "finished":
                self.status = "stopped"

    def reset(self):
        with self.lock:
            self._finish()
            self.counter = None
            self.clear()

    def correct(self, action, uid=None):
        """Let a person fix the count. Every change is written to the log."""
        with self.lock:
            if not self.log:
                return False
            if action == "add":
                self._record(1, self.step_s, 1.0, "added by hand", None)
                return True
            for rec in self.records:
                if rec["id"] == uid and not rec["removed"]:
                    rec["removed"] = True
                    self._log_row(self.step_s, -rec["items"], 1.0, f"removed number {uid}")
                    return True
            return False

    def _record(self, items, seconds, confidence, how, photo):
        self.records.append(dict(id=self.next_id, items=items, t=seconds, removed=False,
                                 confidence=confidence, how=how, photo=photo))
        for old in self.records[:-60]:
            old["photo"] = None             # keep memory use small
        self._log_row(seconds, items, confidence, how, self.next_id)
        self.next_id += 1

    def _log_row(self, seconds, items, confidence, how, number=""):
        when = (datetime.fromtimestamp(self.t0_wall + seconds).strftime("%Y-%m-%d %H:%M:%S")
                if self.mode == "live" else "")
        with open(self.log, "a", newline="") as f:
            csv.writer(f).writerow([number, when, round(seconds, 2), items, round(confidence, 2), how])

    def _photo(self, event):
        if not self.recent:
            return None
        step, img, scale = min(self.recent, key=lambda p: abs(p[0] - event.frame))
        img = img.copy()
        x1, y1, x2, y2 = (int(v * scale) for v in event.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 210, 255), 2)
        h, w = img.shape[:2]                # square crop around the item
        side = min(w, h, int(max(x2 - x1, y2 - y1, 60) * 1.9))
        x = min(max((x1 + x2 - side) // 2, 0), w - side)
        y = min(max((y1 + y2 - side) // 2, 0), h - side)
        img = cv2.resize(img[y:y + side, x:x + side], (180, 180), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _finish(self):
        if self.counter:
            self._write_log()

    # ---- counting ------------------------------------------------------
    def _new_counter(self, w, h, fps):
        self.counter = ItemCounter(w, h, Settings(fps=fps))
        self.logged = set()
        self.log = LOGS / f"{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        with open(self.log, "w", newline="") as f:
            csv.writer(f).writerow(["number", "date_time", "seconds", "items", "confidence", "how"])

    def _write_log(self):
        for e in self.counter.events:
            if id(e) not in self.logged:
                self.logged.add(id(e))
                self._record(e.items, e.time_s, e.confidence, "camera", self._photo(e))

    def _run(self, source, model_path):
        try:
            if CLOUD:
                from light_model import LightModel
                model = LightModel(model_path)
            else:
                from ultralytics import YOLO
                model = YOLO(str(model_path))
            item_ids = {i for i, n in model.names.items() if n in ITEM_CLASSES}
            if not item_ids:
                raise ValueError(f"This model has none of the classes {sorted(ITEM_CLASSES)}.")
            if not CLOUD:
                self.device = pick_device(model)
                model.predict(np.zeros((480, 480, 3), np.uint8), imgsz=480, device=self.device, verbose=False)
            (self._live if self.mode == "live" else self._video)(model, item_ids, source)
        except Exception as e:
            self.status, self.message = "error", str(e)
        finally:
            self.running = False
            if CLOUD:           # do not keep people's videos on the server
                Path(source).unlink(missing_ok=True)

    def _live(self, model, item_ids, source):
        cam, last_seq, last_step = Camera(source, self.recorder.add), 0, -1
        t0, self.t0_wall = time.monotonic(), time.time()
        try:
            while self.running:
                got = cam.latest()
                if got is None:
                    if cam.failed:
                        self.status = "no camera"
                        self.message = "No picture from the camera. Trying again every 2 seconds."
                    elif cam.frame is not None and time.monotonic() - cam.stamp > 3:
                        self.status = "no camera"
                        self.message = "The camera picture has frozen. Check its cable or Wi-Fi."
                    continue
                img, stamp, seq = got
                self.status, self.message = "running", ""
                self.skipped += max(0, seq - last_seq - 1) if last_seq else 0
                last_seq = seq
                step = max(last_step + 1, round((stamp - t0) * self.NOMINAL))
                last_step = step
                self._step(model, item_ids, img, step, self.NOMINAL)
                self.delay_ms = round((time.monotonic() - stamp) * 1000)
        finally:
            cam.stop()

    def _video(self, model, item_ids, path):
        self.t0_wall = 0
        cap = cv2.VideoCapture(path)
        fps, total = cap.get(cv2.CAP_PROP_FPS) or 30, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1
        ok, img = cap.read()
        if not ok:
            raise ValueError("This video could not be read. Try converting it to MP4.")
        i, self.status = 0, "running"
        while ok and self.running:      # every frame, from the first to the last
            if i % FRAME_STEP == 0:
                self._step(model, item_ids, img, i, fps)
            i += 1
            self.progress = min(100, round(100 * i / total))
            ok, img = cap.read()
        cap.release()
        if self.running:
            with self.lock:
                self._finish()
            self.status, self.progress = "finished", 100

    def _step(self, model, item_ids, img, step, fps):
        begin = time.monotonic()
        # When nothing in the picture has moved, the last result still holds: skip the heavy work.
        small = thumbnail(img)
        cut = self.mode == "video" and is_cut(self.last_small, small)
        self.last_small = small
        still = self.mode == "live" and self.dets is not None and np.count_nonzero(cv2.absdiff(small, self.small) > 12) < 8
        self.frames += 1
        if still:
            dets = self.dets
            self.rested += 1
        else:
            dets = detect(model, img, item_ids, device=self.device)
            self.small, self.dets = small, dets   # compare with the last frame really checked
        h, w = img.shape[:2]
        with self.lock:
            if self.counter is None:
                self._new_counter(w, h, fps)
            counter, scale = self.counter, min(1, 480 / max(h, w))
            self.recent.append((step, cv2.resize(img, None, fx=scale, fy=scale), scale))
            self.step_s = step / fps
            if cut:
                counter.scene_cut()
            counter.update(step, dets)
            self._write_log()
        if (self.viewers or self.jpeg is None) and begin - getattr(self, 'last_pic', 0) > 1 / 16:  # screen needs fewer frames than the count
            self.last_pic = begin
            draw(img, counter, step)
            if w > 960:
                img = cv2.resize(img, (960, round(h * 960 / w)))
            self.jpeg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()
            self.jpeg_id += 1
        now = time.monotonic()
        rate = 1 / max(now - getattr(self, "last_done", begin), 1e-3)
        self.last_done = now
        self.fps = rate if not self.fps else 0.9 * self.fps + 0.1 * rate

    def state(self):
        with self.lock:
            good = [r for r in self.records if not r["removed"]]
            now = self.step_s
            size = 60 if self.mode == "live" or now > 120 else 5
            first = max(0, int(now // size) - 11)
            bars = [sum(r["items"] for r in good if r["t"] // size == b) for b in range(first, first + 12)]
            window = min(now, 300)
            lately = sum(r["items"] for r in good if r["t"] > now - 300)
            return dict(status=self.status, message=self.message, mode=self.mode,
                        picture=self.jpeg is not None, cloud=CLOUD,
                        items=sum(r["items"] for r in good),
                        rate=round(lately * 60 / window) if window >= 5 else None,
                        bars=bars, bar_s=size, bar_now=int(now // size) - first,
                        recent=[dict(id=r["id"], items=r["items"], t=r["t"], removed=r["removed"],
                                     clock=(datetime.fromtimestamp(self.t0_wall + r["t"]).strftime("%H:%M:%S")
                                            if self.mode == "live" else f"{r['t']:.1f} s"),
                                     check=r["confidence"] < 0.68, hand=r["how"] != "camera",
                                     photo=r["photo"] is not None) for r in self.records[-40:]],
                        fps=round(self.fps, 1), delay_ms=self.delay_ms, skipped=self.skipped,
                        progress=self.progress, recording=self.recorder.on, device=self.device,
                        session=self.log.stem if self.log else "",
                        rested=round(100 * self.rested / self.frames) if self.frames else 0,
                        log=self.log.name if self.log else None)


app, engine = Flask(__name__), Engine()
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024 if CLOUD else None


@app.before_request
def check_password():
    if not PASSWORD or request.path == "/healthz":
        return None
    a = request.authorization
    if a and a.type == "basic" and hmac.compare_digest((a.password or "").encode(), PASSWORD.encode()):
        return None
    return Response("Password needed", 401, {"WWW-Authenticate": 'Basic realm="Pick counter"'})


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="This video is too big. The limit is 200 MB."), 413


@app.after_request
def allow_fast_counting(r):
    if CLOUD:       # lets the browser use several processor cores
        r.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        r.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
    return r


@app.get("/browser/<path:name>")
def browser_file(name):
    kinds = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}
    return send_from_directory(HERE / "browser", name, mimetype=kinds.get(Path(name).suffix))


@app.get("/cloud-model/<name>")
def cloud_model(name):
    return send_from_directory(HERE / "cloud_models", name, mimetype="application/octet-stream")


@app.get("/model-classes")
def model_classes():
    return send_file(HERE / "cloud_models" / "classes.json")


@app.get("/healthz")
def healthz():
    return "ok"


@app.get("/")
def page():
    return send_file(HERE / "page.html")


@app.get("/state")
def state():
    return jsonify(engine.state())


@app.get("/models")
def models():
    return jsonify(sorted(p.name for p in MODELS.glob(MODEL_TYPE)))


@app.get("/stream")
def stream():
    def gen():
        seen, sent = -1, 0
        engine.viewers += 1
        try:
            while True:
                # Resend a still picture: browsers show a frame only when the next one arrives.
                if engine.jpeg is not None and (engine.jpeg_id != seen or time.monotonic() - sent > 0.4):
                    seen, sent = engine.jpeg_id, time.monotonic()
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + engine.jpeg + b"\r\n"
                time.sleep(0.015)
        finally:
            engine.viewers -= 1
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")


@app.post("/start")
def start():
    d = request.get_json()
    if d["model"] not in [p.name for p in MODELS.glob(MODEL_TYPE)]:
        return jsonify(error="Choose a model from the list."), 400
    source, mode = str(d["source"]).strip(), d.get("mode", "live")
    if CLOUD and mode != "video":
        return jsonify(error="The online version counts video files only."), 400
    if mode == "video":
        path = UPLOADS / Path(source).name
        if not path.is_file():
            return jsonify(error="Choose a video first."), 400
        source = str(path)
    elif not (source.isdigit() or source.startswith(("rtsp://", "http://", "https://"))):
        return jsonify(error="Enter a camera number or an address starting with rtsp:// or http://"), 400
    engine.start(source, d["model"], mode)
    return jsonify(ok=True)


@app.post("/action")
def action():
    name = request.get_json()["name"]
    if name == "stop":
        engine.stop()
    elif name == "reset":
        engine.reset()
    elif name == "record" and engine.running and engine.mode == "live":
        engine.recorder.stop() if engine.recorder.on else engine.recorder.start()
    return jsonify(ok=True)


@app.post("/correct")
def correct():
    d = request.get_json()
    if engine.correct(d["action"], d.get("id")):
        return jsonify(ok=True)
    return jsonify(error="There is no count to change yet."), 400


@app.get("/photo/<int:uid>")
def photo(uid):
    for rec in engine.records:
        if rec["id"] == uid and rec["photo"]:
            return Response(rec["photo"], mimetype="image/jpeg")
    return "", 404


@app.post("/upload")
def upload():
    f = request.files["video"]
    ext = Path(f.filename).suffix.lower()
    if ext not in VIDEO_TYPES:
        return jsonify(error="Use an MP4, AVI, MOV, MKV or WEBM video."), 400
    name = f"{datetime.now():%Y%m%d_%H%M%S}{ext}"
    f.save(UPLOADS / name)
    return jsonify(name=name)


@app.get("/log")
def log():
    return send_file(engine.log, as_attachment=True) if engine.log else ("No counts yet", 404)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    a = p.parse_args()
    print(f"Open http://127.0.0.1:{a.port} in your browser. Press Ctrl+C here to quit.")
    app.run(a.host, a.port, threaded=True)
