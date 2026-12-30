"""Count every bag in a video file or live camera, using the whole picture.
   python count_video.py --weights models/moving_bags.pt --source clip.mp4 --out result.mp4"""
import argparse, csv
import cv2
from counter import ItemCounter, Settings

# Classes that mean "an item is being moved". Any other class counts as empty.
ITEM_CLASSES = {"hand_with_item", "worker_with_bag", "bag"}


def drop_nested(dets, limit=0.85):
    """Remove a box lying almost fully inside a more confident one, or the reverse."""
    kept = []
    for d in sorted(dets, key=lambda d: -d[5]):
        for k in kept:
            w = min(d[2], k[2]) - max(d[0], k[0])
            h = min(d[3], k[3]) - max(d[1], k[1])
            small = min((r[2] - r[0]) * (r[3] - r[1]) for r in (d, k))
            if w > 0 and h > 0 and w * h > limit * small:
                break
        else:
            kept.append(d)
    return kept


def detect(model, img, item_ids, imgsz=480, device=None):
    if hasattr(model, "find"):      # the light version used in the cloud
        return drop_nested([(*d[:4], d[4] in item_ids, d[5]) for d in model.find(img, size=imgsz)])
    r = model.predict(img, conf=0.1, imgsz=imgsz, agnostic_nms=True, iou=0.5,
                      device=device, verbose=False)[0]
    return drop_nested([(*b, int(c) in item_ids, float(s)) for b, c, s in
                        zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())])


def thumbnail(img):
    return cv2.cvtColor(cv2.resize(img, (160, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def is_cut(old, new):
    """True when an edited video jumps to a different shot."""
    return old is not None and cv2.absdiff(old, new).mean() > 30


def draw(img, counter, frame):
    """Green = counted, orange = seen but not counted yet. The number is the bag's own number."""
    thick = max(2, img.shape[1] // 300)
    for t in counter.tracks:
        if t.last_seen != frame:
            continue
        x1, y1, x2, y2 = map(int, t.box)
        colour = (90, 170, 30) if t.counted else (0, 150, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thick)
        cv2.putText(img, str(t.id), (x1 + 4, y1 + 12 * thick), 0, 0.4 * thick, colour, thick)


def run(weights, source, out=None, imgsz=480, show=False, fps=None, min_move=0.35, count_conf=0.6):
    from ultralytics import YOLO
    model = YOLO(weights)
    item_ids = {i for i, n in model.names.items() if n in ITEM_CLASSES}
    if not item_ids:
        raise SystemExit(f"Model needs one of the classes {sorted(ITEM_CLASSES)}, "
                         f"found {list(model.names.values())}")
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))
    fps = fps or cap.get(cv2.CAP_PROP_FPS) or 30
    ok, img = cap.read()
    if not ok: raise SystemExit(f"Cannot read {source}")
    h, w = img.shape[:2]
    counter = ItemCounter(w, h, Settings(fps=fps, min_move=min_move, count_conf=count_conf))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if out else None
    i, small = 0, None
    while ok:
        old, small = small, thumbnail(img)
        if is_cut(old, small):
            counter.scene_cut()
        counter.update(i, detect(model, img, item_ids, imgsz))
        if writer or show:
            draw(img, counter, i)
            cv2.putText(img, f"Items {counter.items}", (10, 40), 0, 1.2, (0, 0, 0), 6)
            cv2.putText(img, f"Items {counter.items}", (10, 40), 0, 1.2, (255, 255, 255), 2)
            if writer: writer.write(img)
            if show:
                cv2.imshow("Pick counter (q = stop)", img)
                if cv2.waitKey(1) == ord("q"): break
        ok, img = cap.read(); i += 1
    cap.release()
    if writer: writer.release()
    return counter


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="models/moving_bags.pt")
    p.add_argument("--source", required=True, help="video path, or 0 for a live camera")
    p.add_argument("--out", help="save annotated video here")
    p.add_argument("--csv", default="events.csv")
    p.add_argument("--imgsz", type=int, default=480)
    p.add_argument("--fps", type=float, help="override if the camera reports it wrongly")
    p.add_argument("--min-move", type=float, default=0.35,
                   help="how far a bag must move to count, in box diagonals; 0 also counts still bags")
    p.add_argument("--count-conf", type=float, default=0.6,
                   help="lower it if bags are missed, raise it if other things are counted")
    p.add_argument("--show", action="store_true")
    a = p.parse_args()
    c = run(a.weights, a.source, a.out, a.imgsz, a.show, a.fps, a.min_move, a.count_conf)
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["time_s", "bag_number", "items", "confidence"])
        w.writerows([round(e.time_s, 2), e.track_id, e.items, round(e.confidence, 2)] for e in c.events)
    print(f"Items: {c.items}")
