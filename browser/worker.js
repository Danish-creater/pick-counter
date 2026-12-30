// Finds and follows bags away from the page itself, so the page stays smooth.
importScripts('ort.wasm.min.js', 'counter.js');
const ITEMS = new Set(['hand_with_item', 'worker_with_bag', 'bag']), SIZE = 480;
let net, loaded = '', size = '', queue = Promise.resolve(), names, counter, old = null, last = -1, W0, H0;

function find(out, k, left, top, w, h) {
  const [, rows, n] = out.dims, d = out.data, c = [];
  for (let i = 0; i < n; i++) {
    let best = 0, cls = 0;
    for (let r = 4; r < rows; r++) if (d[r * n + i] > best) { best = d[r * n + i]; cls = r - 4; }
    if (best > .1) c.push([d[i] - d[2 * n + i] / 2, d[n + i] - d[3 * n + i] / 2, d[i] + d[2 * n + i] / 2, d[n + i] + d[3 * n + i] / 2, ITEMS.has(names[cls]), best]);
  }
  c.sort((a, b) => b[5] - a[5]);
  const keep = [];
  for (const b of c) if (!keep.some(q => Counting.iou(q, b) > .5)) keep.push(b);
  const lim = (v, m) => Math.min(m, Math.max(0, v));
  return keep.map(b => [lim((b[0] - left) / k, w), lim((b[1] - top) / k, h), lim((b[2] - left) / k, w), lim((b[3] - top) / k, h), b[4], b[5]]);
}

function prepare(px, w, h) {       // resize exactly as the Python version does, then add grey edges
  const k = SIZE / Math.max(h, w), nw = Math.round(w * k), nh = Math.round(h * k);
  const left = Math.round((32 - nw % 32) % 32 / 2 - .1), top = Math.round((32 - nh % 32) % 32 / 2 - .1);
  const W = Math.ceil(nw / 32) * 32, H = Math.ceil(nh / 32) * 32, a = new Float32Array(3 * W * H).fill(114 / 255);
  const xs = [], fx = [];
  for (let x = 0; x < nw; x++) { const s = Math.min(w - 1, Math.max(0, (x + .5) * w / nw - .5)); xs[x] = Math.min(w - 2, s | 0); fx[x] = s - xs[x]; }
  for (let y = 0; y < nh; y++) {
    const s = Math.min(h - 1, Math.max(0, (y + .5) * h / nh - .5)), y0 = Math.min(h - 2, s | 0), f = s - y0;
    for (let x = 0; x < nw; x++) {
      const i = (y0 * w + xs[x]) * 4, j = i + w * 4, g = fx[x], o = (y + top) * W + x + left;
      for (let c = 0; c < 3; c++)
        a[c * W * H + o] = ((px[i + c] * (1 - g) + px[i + 4 + c] * g) * (1 - f) + (px[j + c] * (1 - g) + px[j + 4 + c] * g) * f) / 255;
    }
  }
  return {a, W, H, k, left, top};
}

function isCut(px, w, h) {         // an edited video jumping to another shot
  const n = 80, t = new Float32Array(n * n), cw = w / n, ch = h / n;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    let s = 0;
    for (let v = 0; v < 4; v++) for (let u = 0; u < 4; u++) {
      const i = (((y + (v + .5) / 4) * ch | 0) * w + ((x + (u + .5) / 4) * cw | 0)) * 4;
      s += .299 * px[i] + .587 * px[i + 1] + .114 * px[i + 2];
    }
    t[y * n + x] = s / 16;
  }
  let d = 0;
  if (old) for (let i = 0; i < t.length; i++) d += Math.abs(t[i] - old[i]);
  const cut = !!old && d / t.length > 30;
  old = t;
  return cut;
}

async function look(px, w, h) {
  const p = prepare(px, w, h);
  const r = await net.run({[net.inputNames[0]]: new ort.Tensor('float32', p.a, [1, 3, p.H, p.W])});
  return Counting.dropNested(find(r[net.outputNames[0]], p.k, p.left, p.top, w, h));
}

onmessage = ({data}) => { queue = queue.then(() => handle(data)); };   // strictly one at a time

async function handle(m) {
  try {
    if (m.do === 'load') {
      ort.env.wasm.wasmPaths = new URL('./', location.href).href;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(6, Math.max(1, (navigator.hardwareConcurrency || 2) >> 1)) : 1;
      if (loaded !== m.model) {     // keep the model in memory: loading it for every video wastes memory
        if (net) { await net.release(); net = null; loaded = ''; size = ''; }
        const r = await fetch(m.model);
        if (!r.ok) throw new Error('The bag model could not be downloaded.');
        net = await ort.InferenceSession.create(await r.arrayBuffer(), {executionProviders: ['wasm']});
        loaded = m.model;
      }
      names = m.names;
      counter = new Counting.ItemCounter(m.w, m.h, m.fps); old = null; last = -1;
      let t = 0;
      const fresh = size !== m.w + 'x' + m.h;
      size = m.w + 'x' + m.h; W0 = m.w; H0 = m.h;
      for (let i = 0; fresh && i < 4; i++) { t = performance.now(); await look(new Uint8ClampedArray(m.w * m.h * 4), m.w, m.h); t = performance.now() - t; }   // warm up
      postMessage({ready: true, job: m.job, ms: t, threads: ort.env.wasm.numThreads});
    } else if (m.do === 'frame') {
      const w = W0, h = H0, t0 = performance.now(), px = new Uint8ClampedArray(m.pixels);
      if (isCut(px, w, h)) counter.sceneCut();
      const before = counter.events.length, frame = Math.max(last + 1, Math.round(m.time * counter.fps));
      last = frame;
      counter.update(frame, await look(px, w, h));
      postMessage({done: true, job: m.job, time: m.time, ms: performance.now() - t0, events: counter.events.slice(before),
                   boxes: counter.tracks.filter(t => t.last === frame).map(t => ({id: t.id, box: t.box, counted: t.counted}))});
    } else if (m.do === 'reset') { counter.tracks = []; counter.events = []; }
  } catch (e) { postMessage({error: String(e && e.message || e), job: m.job}); }
}
