// The same counting rules as counter.py, for use inside the browser. Change both together.
(function (root) {
  const S = {start: .35, count: .6, keep: .1, minSeen: 3, minMove: .35, lost: 1, lostStill: 3, lostEdge: .15, vote: .3};
  const iou = (a, b) => {
    const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
    if (w <= 0 || h <= 0) return 0;
    const area = r => (r[2] - r[0]) * (r[3] - r[1]);
    return w * h / (area(a) + area(b) - w * h);
  };
  const cx = b => (b[0] + b[2]) / 2, cy = b => (b[1] + b[3]) / 2, diag = b => Math.hypot(b[2] - b[0], b[3] - b[1]);
  function shift(a, b) {            // the whole box must move, not just one side
    let t = 0;
    for (const i of [0, 1]) {
      const p = b[i] - a[i], q = b[i + 2] - a[i + 2];
      if (p * q > 0) t += Math.min(Math.abs(p), Math.abs(q)) ** 2;
    }
    return Math.sqrt(t);
  }
  function dropNested(dets, limit = .85) {
    const kept = [];
    for (const d of [...dets].sort((a, b) => b[5] - a[5])) {
      if (!kept.some(k => {
        const w = Math.min(d[2], k[2]) - Math.max(d[0], k[0]), h = Math.min(d[3], k[3]) - Math.max(d[1], k[1]);
        return w > 0 && h > 0 && w * h > limit * Math.min((d[2] - d[0]) * (d[3] - d[1]), (k[2] - k[0]) * (k[3] - k[1]));
      })) kept.push(d);
    }
    return kept;
  }
  class ItemCounter {
    constructor(w, h, fps) { this.w = w; this.h = h; this.fps = fps; this.tracks = []; this.events = []; this.next = 1; }
    frames(s) { const v = s * this.fps, r = Math.round(v); return Math.max(1, r - v === .5 && r % 2 ? r - 1 : r); }  // rounds like Python
    sceneCut() { this.tracks = []; }
    update(frame, dets) {           // a detection is [x1, y1, x2, y2, hasItem, confidence]
      const strongOrWeak = [...dets.filter(d => d[5] >= S.start), ...dets.filter(d => d[5] >= S.keep && d[5] < S.start)];
      this.tracks = this.tracks.filter(t => frame - t.last <= this.patience(t));
      for (const d of this.match(strongOrWeak, frame)) {
        if (d[5] < S.start) continue;
        const box = d.slice(0, 4);
        if (this.tracks.some(t => t.last === frame && iou(t.box, box) > .5)) continue;
        this.tracks.push({id: this.next++, box, last: frame, start: [...box], votes: [[d[4], d[5]]], vx: 0, vy: 0,
                          seen: 1, moved: 0, counted: false, whole: 0});
      }
      for (const t of this.tracks) if (t.last === frame) this.judge(t, frame);
    }
    patience(t) {
      const m = .01 * Math.max(this.w, this.h), b = t.box;
      if ((b[0] <= m && t.vx < 0) || (b[2] >= this.w - m && t.vx > 0) || (b[1] <= m && t.vy < 0) || (b[3] >= this.h - m && t.vy > 0))
        return Math.max(2, this.frames(S.lostEdge));
      return this.frames(t.moved >= S.minMove ? S.lost : S.lostStill);
    }
    match(dets, frame) {
      const pairs = [];
      this.tracks.forEach((t, ti) => {
        const gap = frame - t.last, size = Math.max(diag(t.box), 1e-6), g = t.moved >= S.minMove ? gap : Math.min(gap, 3);
        const ex = cx(t.box) + t.vx * g, ey = cy(t.box) + t.vy * g;
        const reach = t.seen < 3 ? 1 : Math.min(.6 + .04 * (gap - 1), 1);
        dets.forEach((d, di) => {
          const ratio = diag(d) / size, cost = Math.hypot(cx(d) - ex, cy(d) - ey) / size;
          if (cost <= reach && ratio > .4 && ratio < 2.5) pairs.push([cost + .02 * (gap - 1) + (d[5] < S.start ? .1 : 0), ti, di]);
        });
      });
      pairs.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
      const ut = new Set(), ud = new Set();
      for (const [, ti, di] of pairs) if (!ut.has(ti) && !ud.has(di)) { ut.add(ti); ud.add(di); this.observe(this.tracks[ti], dets[di], frame); }
      return dets.filter((_, i) => !ud.has(i));
    }
    observe(t, d, frame) {
      const ox = cx(t.box), oy = cy(t.box), gap = frame - t.last;
      t.box = d.slice(0, 4);
      const dx = cx(t.box) - ox, dy = cy(t.box) - oy;
      if (t.seen < 3 && Math.hypot(dx, dy) > .5 * diag(t.box)) t.start = [t.start[0] + dx, t.start[1] + dy, t.start[2] + dx, t.start[3] + dy];
      if (t.seen === 1) { t.vx = dx / gap; t.vy = dy / gap; }
      else { t.vx = .6 * t.vx + .4 * dx / gap; t.vy = .6 * t.vy + .4 * dy / gap; }
      t.last = frame; t.seen++;
      t.votes.push([d[4], d[5]]);
      if (t.votes.length > Math.max(5, this.frames(S.vote))) t.votes.shift();
    }
    judge(t, frame) {
      const m = .01 * Math.max(this.w, this.h), b = t.box;
      if (b[0] > m && b[1] > m && b[2] < this.w - m && b[3] < this.h - m) t.whole++;
      const need = t.whole >= 3 ? S.minMove : 3 * S.minMove;
      const conf = t.votes.filter(v => v[0]).map(v => v[1]), yes = conf.reduce((a, c) => a + c, 0);
      const share = yes / (t.votes.reduce((a, v) => a + v[1], 0) || 1e-9);
      if (share < .2 && t.votes.length >= 3) { t.counted = false; t.start = [...b]; }
      t.moved = share < .2 ? 0 : Math.max(t.moved, shift(t.start, b) / Math.max(diag(b), 1e-6));
      const sure = yes / Math.max(conf.length, 1);
      if (!t.counted && share > .6 && sure >= S.count && t.seen >= S.minSeen && t.moved >= need) {
        t.counted = true;
        this.events.push({frame, t: frame / this.fps, id: t.id, confidence: sure, box: [...b]});
      }
    }
  }
  root.Counting = {ItemCounter, dropNested, iou};
  if (typeof module !== 'undefined') module.exports = root.Counting;
})(typeof self !== 'undefined' ? self : globalThis);
