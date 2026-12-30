// Counts a video or a live camera inside the browser. The pictures never leave this computer.
const Local = (() => {
  const GAP = .075;                 // never leave more than this many video seconds unchecked
  const REST = .045;                // checking more often than this only heats the computer
  let w = null, job = 0, video, url, canvas, g, st = null, busy, seen, checked, waiting, avg, pc = 50, recs, id, small, hold = document.createElement('canvas'), hc = hold.getContext('2d', {willReadFrequently: true}), cam = null, zero, prev;

  function stop(status = 'stopped') {
    job++;                          // anything still on its way is now ignored
    if (video) { video.pause(); video.onended = video.onerror = null; }
    if (cam) { cam.getTracks().forEach(t => { t.onended = null; t.stop(); }); cam = null; video.srcObject = null; }
    if (st) st.status = status;
  }
  const open = () => new Promise((ok, bad) => {
    video.onloadeddata = ok; video.onerror = () => bad(new Error('unreadable'));
    setTimeout(() => bad(new Error('unreadable')), 15000);
    if (cam) { video.srcObject = cam; video.play().catch(bad); } else { video.src = url; video.load(); }
  });

  // Returns false when this browser cannot play the video, so the server can be used instead.
  async function start(file, model, names) {
    stop(); video = document.getElementById('vid'); canvas = document.getElementById('cv');
    if (!video.requestVideoFrameCallback) return false;
    if (url) { URL.revokeObjectURL(url); url = null; }
    if (file instanceof MediaStream) cam = file; else url = URL.createObjectURL(file);
    try { await open(); } catch { stop(); video.removeAttribute('src'); st = null; return false; }
    if (!video.videoWidth) { stop(); st = null; return false; }
    const k = Math.min(1, 960 / Math.max(video.videoWidth, video.videoHeight));
    canvas.width = Math.round(video.videoWidth * k); canvas.height = Math.round(video.videoHeight * k);
    hold.width = canvas.width; hold.height = canvas.height;
    g = canvas.getContext('2d'); g.drawImage(video, 0, 0, canvas.width, canvas.height);
    recs = []; id = 1; busy = false; seen = 0; checked = -1; waiting = false; avg = 50; small = document.createElement('canvas');
    st = {status: 'starting', message: '', session: 'b' + Date.now(), name: cam ? 'live camera' : file.name, live: !!cam, wall: Date.now(), rate: 0, ended: false};
    const mine = job;
    try {
      await new Promise((ok, bad) => {
        if (!w) w = new Worker('/browser/worker.js');
        w.onerror = e => bad(new Error(e.message || 'The counter could not start.'));
        w.onmessage = ({data}) => {
          if (data.job !== mine) return;
          if (data.ready) { if (data.ms) pc = 1.3 * data.ms + 8; avg = pc; ok(); } else bad(new Error(data.error));
        };
        w.postMessage({do: 'load', job, model: '/cloud-model/' + encodeURIComponent(model), names, w: canvas.width, h: canvas.height, fps: 30});
      });
    } catch (e) { console.error(e); stop(); drop(); st = null; return false; }
    if (job !== mine) return true;       // Stop was pressed meanwhile
    w.onmessage = result; w.onerror = e => fail(e.message);
    st.status = 'running';
    zero = performance.now(); st.wall = Date.now(); prev = 0;
    if (cam) cam.getVideoTracks()[0].onended = () => fail('The camera was disconnected. Check its cable, then start again.');
    else video.onended = () => { st.ended = true; finish(); };
    video.requestVideoFrameCallback((n, meta) => frame(mine, meta));
    video.playbackRate = cam ? 1 : pace();
    grab(0);                        // playing starts when the first picture has been checked
    return true;
  }
  const pace = () => Math.max(.1, Math.min(1, Math.round(66 / (avg + 6) * 20) / 20));
  const drop = () => { if (w) { w.terminate(); w = null; } };
  const fail = m => { stop('error'); drop(); st.message = m || 'Counting stopped unexpectedly.'; };
  const play = () => { if (st && st.status === 'running' && !st.ended && !document.hidden) video.play().catch(() => {}); };
  function finish() { if (st.status === 'running' && !busy) { if (seen > checked + .001) grab(seen); else stop('finished'); } }

  function frame(mine, meta) {
    if (mine !== job || !st || st.status !== 'running') return;
    seen = cam ? (performance.now() - zero) / 1000 : meta.mediaTime;   // live: always the newest picture
    if (seen - checked < REST && !st.ended) { /* too soon */ }
    else if (!busy) grab(seen);
    else if (!cam && seen - checked >= GAP - .02) { waiting = true; video.pause(); }   // let the counter catch up
    video.requestVideoFrameCallback((n, m) => frame(mine, m));
  }
  function grab(t) {
    busy = true; checked = t;
    hc.drawImage(video, 0, 0, hold.width, hold.height);     // the picture being checked, shown with its boxes later
    const pixels = hc.getImageData(0, 0, hold.width, hold.height).data.buffer;
    w.postMessage({do: 'frame', job, pixels, time: t}, [pixels]);
  }
  function result({data: m}) {
    if (m.job !== job || !st || st.status !== 'running') return;
    if (m.error) return fail(m.error);
    busy = false; avg = pc = .9 * avg + .1 * m.ms; st.now = m.time;
    g.drawImage(hold, 0, 0);
    for (const e of m.events) recs.push({id: id++, items: 1, t: e.t, removed: false, confidence: e.confidence, hand: false, photo: photo(e.box)});
    const t = Math.max(2, canvas.width / 300);
    g.lineWidth = t; g.font = `600 ${11 * t}px sans-serif`;
    for (const b of m.boxes) {
      g.strokeStyle = g.fillStyle = b.counted ? '#1eaa5a' : '#ff9600';
      g.strokeRect(b.box[0], b.box[1], b.box[2] - b.box[0], b.box[3] - b.box[1]);
      g.fillText(b.id, b.box[0] + 4, b.box[1] + 11 * t);
    }
    // Slow computers play the video a little slower instead of missing bags.
    if (cam) {
      const n = performance.now(); if (prev) st.rate = st.rate ? .9 * st.rate + 100 / (n - prev) : 1000 / (n - prev); prev = n;
      if (video.paused) play();
      return;
    }
    const rate = pace();
    if (Math.abs(video.playbackRate - rate) > .04) video.playbackRate = rate;
    if (waiting || st.ended) {
      waiting = false;
      if (seen > checked + .001) grab(seen);
    }
    if (st.ended) finish(); else if (video.paused) play();
  }
  function photo(b) {
    const W = canvas.width, H = canvas.height, s = Math.min(W, H, Math.max(b[2] - b[0], b[3] - b[1], 60) * 1.9);
    const x = Math.min(Math.max((b[0] + b[2] - s) / 2, 0), W - s), y = Math.min(Math.max((b[1] + b[3] - s) / 2, 0), H - s), k = 180 / s;
    small.width = small.height = 180;
    const c = small.getContext('2d'); c.drawImage(canvas, x, y, s, s, 0, 0, 180, 180);
    c.strokeStyle = '#ffd200'; c.lineWidth = 3; c.strokeRect((b[0] - x) * k, (b[1] - y) * k, (b[2] - b[0]) * k, (b[3] - b[1]) * k);
    return small.toDataURL('image/jpeg', .8);
  }
  document.addEventListener('visibilitychange', () => { if (st && st.status === 'running') document.hidden ? video.pause() : play(); });

  const clock = r => st.live ? new Date(st.wall + r.t * 1000).toLocaleTimeString('en-GB') : r.t.toFixed(1) + ' s';
  function state() {                // the same answer the server's /state gives
    const now = st.now || 0, good = recs.filter(r => !r.removed), size = st.live || now > 120 ? 60 : 5, first = Math.max(0, Math.floor(now / size) - 11), win = Math.min(now, 300);
    return {status: st.status, message: st.message, mode: st.live ? 'live' : 'video', delay_ms: Math.round(avg), cloud: true, picture: true, items: good.length, session: st.session, log: 1,
      rate: win >= 5 ? Math.round(good.filter(r => r.t > now - 300).length * 60 / win) : null,
      bars: Array.from({length: 12}, (_, i) => good.filter(r => Math.floor(r.t / size) === first + i).length), bar_s: size, bar_now: Math.floor(now / size) - first,
      recent: recs.slice(-40).map(r => ({...r, clock: clock(r), check: r.confidence < .68})),
      progress: st.status === 'finished' ? 100 : 100 * now / (video.duration || 1), speed: st.live ? 0 : video.playbackRate, fps: st.rate};
  }
  function correct(d) {
    if (d.action === 'add') recs.push({id: id++, items: 1, t: st.now || 0, removed: false, confidence: 1, hand: true, photo: null});
    else { const r = recs.find(r => r.id === d.id); if (r) r.removed = true; }
  }
  function reset() { recs = []; st.session = 'b' + Date.now(); if (w) w.postMessage({do: 'reset'}); }
  function save() {
    const rows = [['number', 'time', 'items', 'confidence', 'how'], ...recs.map(r => [r.id, clock(r), r.removed ? 0 : 1, r.confidence.toFixed(2), r.removed ? 'removed by hand' : r.hand ? 'added by hand' : 'camera'])];
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([rows.map(r => r.join(',')).join('\r\n')], {type: 'text/csv'}));
    a.download = st.name.replace(/\.[^.]+$/, '') + ' count.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  }
  // Asks for permission, then opens the chosen camera. Throws a message people can act on.
  async function camera(deviceId) {
    if (!navigator.mediaDevices) throw new Error('This browser does not allow cameras here.');
    try {
      return await navigator.mediaDevices.getUserMedia({audio: false, video: {width: {ideal: 1280}, height: {ideal: 720}, frameRate: {ideal: 30},
        ...(deviceId ? {deviceId: {exact: deviceId}} : {facingMode: 'environment'})}});
    } catch (e) {
      throw new Error({NotAllowedError: 'The camera is blocked. Click the camera or lock icon beside the web address, allow the camera, then try again.',
        NotFoundError: 'No camera was found. Plug one in and try again.', OverconstrainedError: 'That camera is not connected any more. Choose another one.',
        NotReadableError: 'Another program is using the camera. Close it (for example the black app window, Zoom or Teams) and try again.'}[e.name] || 'The camera could not be opened: ' + e.message);
    }
  }
  const cameras = async () => navigator.mediaDevices ? (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === 'videoinput') : [];
  return {camera, cameras, start, stop, state, correct, reset, save, clear: () => { stop(); st = null; }, get active() { return !!st; }};
})();
