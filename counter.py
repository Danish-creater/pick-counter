"""Follows every bag across the whole picture and counts each one once.
No zone is needed. No ML dependency, so it can be tested alone.

A detection is (x1, y1, x2, y2, has_item, confidence).
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Settings:
    fps: float = 30.0
    start_conf: float = 0.35   # confidence needed to notice a new bag
    count_conf: float = 0.6    # average confidence needed to count it as a bag
    keep_conf: float = 0.1     # weaker sightings still help to follow a known bag
    min_seen: int = 3          # sightings needed before a bag may count
    min_move: float = 0.35     # it must move this far (in box diagonals); stacked bags do not
    lost_s: float = 1.0        # a hidden moving bag is remembered this long
    lost_still_s: float = 3.0  # a hidden bag that was lying still
    lost_edge_s: float = 0.15  # a bag that went out of the picture
    vote_s: float = 0.3        # time used to decide "with bag" / "empty"

    def frames(self, seconds):
        return max(1, round(seconds * self.fps))


@dataclass
class Event:
    frame: int
    time_s: float
    track_id: int
    items: int
    confidence: float
    box: tuple = None


@dataclass
class Track:
    id: int
    box: np.ndarray
    last_seen: int
    start: np.ndarray            # its box when it began carrying an item
    votes: deque
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    seen: int = 1
    moved: float = 0.0
    counted: bool = False
    whole: int = 0               # sightings clear of the picture edge

    @property
    def centre(self):
        return (self.box[:2] + self.box[2:]) / 2

    @property
    def size(self):
        return float(np.linalg.norm(self.box[2:] - self.box[:2]))


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return w * h / (area(a) + area(b) - w * h)


def shift(a, b):
    """How far a whole box moved. If only one side moved, the bag was just partly covered."""
    total = 0.0
    for i in (0, 1):
        p, q = b[i] - a[i], b[i + 2] - a[i + 2]
        if p * q > 0:
            total += min(abs(p), abs(q)) ** 2
    return total ** 0.5


class ItemCounter:
    def __init__(self, width, height, settings=None):
        self.w, self.h = width, height
        self.s = settings or Settings()
        self.tracks, self.events = [], []
        self.next_id = 1

    @property
    def items(self):
        return len(self.events)

    def update(self, frame, detections):
        """Process one frame. Call for every frame, even with no detections."""
        s = self.s
        strong = [d for d in detections if d[5] >= s.start_conf]
        weak = [d for d in detections if s.keep_conf <= d[5] < s.start_conf]
        self.tracks = [t for t in self.tracks if frame - t.last_seen <= self._patience(t)]
        free = list(self.tracks)
        new = [d for d in self._match(free, strong + weak, frame) if d[5] >= s.start_conf]
        for d in new:
            box = np.array(d[:4], float)
            if any(t.last_seen == frame and iou(t.box, box) > 0.5 for t in self.tracks):
                continue  # second box on a bag that is already followed
            t = Track(self.next_id, box, frame, box.copy(),
                      deque(maxlen=max(5, s.frames(s.vote_s))))
            t.votes.append((bool(d[4]), float(d[5])))
            self.next_id += 1
            self.tracks.append(t)
        for t in self.tracks:
            if t.last_seen == frame:
                self._judge(t, frame)

    def scene_cut(self):
        """The video jumped to another shot: old positions mean nothing now."""
        self.tracks = []

    def _patience(self, t):
        s, (vx, vy), m = self.s, t.velocity, 0.01 * max(self.w, self.h)
        if ((t.box[0] <= m and vx < 0) or (t.box[2] >= self.w - m and vx > 0)
                or (t.box[1] <= m and vy < 0) or (t.box[3] >= self.h - m and vy > 0)):
            return max(2, s.frames(s.lost_edge_s))
        return s.frames(s.lost_s if t.moved >= s.min_move else s.lost_still_s)

    def _match(self, free, detections, frame):
        """Give each detection to the nearest expected bag. Returns the unmatched ones."""
        pairs = []
        for ti, t in enumerate(free):
            gap, size = frame - t.last_seen, t.size
            expected = t.centre + t.velocity * (gap if t.moved >= self.s.min_move else min(gap, 3))
            reach = 1.0 if t.seen < 3 else min(0.6 + 0.04 * (gap - 1), 1.0)
            for di, d in enumerate(detections):
                ratio = np.hypot(d[2] - d[0], d[3] - d[1]) / max(size, 1e-6)
                cost = np.hypot((d[0] + d[2]) / 2 - expected[0],
                                (d[1] + d[3]) / 2 - expected[1]) / max(size, 1e-6)
                if cost <= reach and 0.4 < ratio < 2.5:
                    pairs.append((cost + 0.02 * (gap - 1) + 0.1 * (d[5] < self.s.start_conf), ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):
            if ti not in used_t and di not in used_d:
                used_t.add(ti); used_d.add(di)
                self._observe(free[ti], detections[di], frame)
        free[:] = [t for i, t in enumerate(free) if i not in used_t]
        return [d for i, d in enumerate(detections) if i not in used_d]

    def _observe(self, t, d, frame):
        old, gap = t.centre, frame - t.last_seen
        t.box = np.array(d[:4], float)
        if t.seen < 3 and np.linalg.norm(t.centre - old) > 0.5 * t.size:
            t.start = t.start + np.tile(t.centre - old, 2)   # a first big jump may be the bag next to it
        step = (t.centre - old) / gap
        t.velocity = step if t.seen == 1 else 0.6 * t.velocity + 0.4 * step
        t.last_seen = frame
        t.seen += 1
        t.votes.append((bool(d[4]), float(d[5])))

    def _judge(self, t, frame):
        m = 0.01 * max(self.w, self.h)
        if t.box[0] > m and t.box[1] > m and t.box[2] < self.w - m and t.box[3] < self.h - m:
            t.whole += 1
        # A bag cut off by the edge must move further, so its last sliver is not counted again.
        needed = self.s.min_move if t.whole >= 3 else 3 * self.s.min_move
        yes = sum(c for item, c in t.votes if item)
        share = yes / (sum(c for _, c in t.votes) or 1e-9)
        if share < 0.2 and len(t.votes) >= 3:   # an empty-handed worker may come back with a bag
            t.counted, t.start = False, t.box.copy()
        t.moved = max(t.moved, shift(t.start, t.box) / max(t.size, 1e-6))
        if share < 0.2:
            t.moved = 0.0
        conf = [c for item, c in t.votes if item]
        sure = sum(conf) / max(len(conf), 1)
        if (not t.counted and share > 0.6 and sure >= self.s.count_conf and t.seen >= self.s.min_seen
                and t.moved >= needed):
            t.counted = True
            self.events.append(Event(frame, frame / self.s.fps, t.id, 1,
                                     sure, tuple(t.box)))
