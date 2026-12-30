"""Counting-logic tests, using made-up boxes.   python test_counter.py"""
import random
from counter import ItemCounter, Settings

W, H = 640, 480


def clip(x, y, w=110, h=80, item=True, conf=.8):
    b = (max(0, x - w / 2), max(0, y - h / 2), min(W, x + w / 2), min(H, y + h / 2))
    return (*b, item, conf) if b[2] - b[0] > 15 and b[3] - b[1] > 15 else None


def play(scene, frames, fps=30, miss=0, jitter=0, weak=0, step=1, seed=0):
    rng, c = random.Random(seed), ItemCounter(W, H, Settings(fps=fps))
    for f in range(0, frames, step):
        dets = []
        for d in scene(f):
            if d is None or rng.random() < miss: continue
            j = [v + rng.gauss(0, jitter) for v in d[:4]]
            dets.append((*j, d[4], .2 if rng.random() < weak else d[5]))
        c.update(f, dets)
    return c.items


def belt(n, gap=130, v=6):
    """n bags in a row crossing the picture from left to right."""
    return (lambda f: [clip(v * f - gap * k - 40, 240) for k in range(n)]), int((gap * n + W + 100) / v)

def stack_and_carry(f):
    """Six still bags; one more is carried past them."""
    return [clip(80 + 120 * (k % 3), 60 + 90 * (k // 3)) for k in range(6)] + [clip(600 - 3 * f, 380)]

def hidden(f):
    """One bag hidden for 0.6 s halfway."""
    return [] if 40 <= f < 58 else [clip(50 + 5 * f, 240)]

def pause(f):
    """One bag stops for 3 s, then goes on."""
    return [clip(100 + 5 * (min(f, 40) + max(0, f - 130)), 240)]

def trips(f):
    """One worker stays in the picture and makes 3 trips: bag out, empty back."""
    t = f % 80
    return [clip(100 + 10 * t if t < 40 else 500 - 10 * (t - 40), 240, 90, 200, t < 40)]

def covered(f):
    """A still bag, half covered by a worker's leg for a while."""
    return [(200 + (60 if 30 < f < 70 else 0), 200, 320, 290, True, .8)]

def cross(f):
    """Two bags pass each other."""
    return [clip(20 + 5 * f, 200), clip(620 - 5 * f, 290)]


ok = []
def check(name, got, want):
    ok.append(got == want)
    print("PASS" if got == want else "FAIL", name, got, "expected", want)

s, n = belt(20)
check("20 bags on a belt", play(s, n), 20)
check("20% of sightings missed, shaky boxes", play(s, n, miss=.2, jitter=3), 20)
check("40% of sightings weak", play(s, n, weak=.4, jitter=3), 20)
check("slow computer, 10 frames per second", play(s, n, step=3, jitter=2), 20)
s2, n2 = belt(20, v=16)
check("fast belt", play(s2, n2, jitter=2), 20)
s3, n3 = belt(20, v=2)
check("slow belt", play(s3, n3, miss=.1, jitter=2), 20)
check("stacked bags are ignored", play(stack_and_carry, 220, jitter=3), 1)
check("bag hidden for a moment", play(hidden, 110, jitter=2), 1)
check("bag that stops and goes on", play(pause, 230, jitter=2), 1)
check("one worker, three trips", play(trips, 240, jitter=2), 3)
check("still bag half covered", play(covered, 100, jitter=2), 0)
check("two bags crossing", play(cross, 130, jitter=2), 2)
raise SystemExit(0 if all(ok) else 1)
