// SPDX-License-Identifier: MIT
//
// kairos · live listening demo, browser side.
// Mic -> AudioWorklet -> 10 ms Float32 batches -> WebSocket -> local server.
// Server frames -> canvas timeline + synthesised drone and event ticks.
// Audio is never recorded or stored: PCM batches exist only until sent.

'use strict';

// ---------------------------------------------------------------- constants
const FS = 48000;
const BATCH = 480;              // samples per binary message (10 ms)
const HISTORY_S = 6;            // seconds visible left of "now"
const NOW_FRAC = 0.85;          // x position of "now"
const VIS_LAG = 0.06;           // s; display runs this far behind newest data
const AUDIO_LAG = 0.025;        // s; ticks scheduled this far behind nominal arrival
const COCH_N = 84;
const COL_DT = 0.02;            // s per cochlea ribbon column
const RING = 512;               // ribbon columns kept (10.24 s)
const BG_TAU = 0.15;            // s; background smoothing
const FALLBACK_TAU = 0.5;       // s; smoothing of S1 used when S2 is absent
const S2_HOLD = 3.0;            // s; an S2 value counts as "present" this long
const DRONE_F0 = 110;
const LOW_LEVEL_DB = -50;
const LOW_LEVEL_S = 3;
const CLIP_DB = -1;

const LITTLE_ENDIAN = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

const KIND_LABEL = { onset: 'έναρξη', phoneme: 'φώνημα', word: 'λέξη', note: 'νότα' };
const KIND_HUE = { onset: 40, phoneme: 140, word: 190, note: 300 };

// ---------------------------------------------------------------- DOM
const $ = (id) => document.getElementById(id);
const el = {
  canvas: $('scene'), model: $('model'), start: $('start'), panel: $('panel'),
  toggle: $('toggle'), status: $('status'), error: $('error'),
  gain: $('gain'), gainVal: $('gain-val'), gainRow: $('gain-row'),
  meterBar: $('meter-bar'), levelVal: $('level-val'), levelHint: $('level-hint'),
  volume: $('volume'), volumeVal: $('volume-val'),
  muteDrone: $('mute-drone'), muteTicks: $('mute-ticks'),
  slotStartToggle: $('slot-start-toggle'), slotStartGain: $('slot-start-gain'),
  slotPanelToggle: $('slot-panel-toggle'), slotPanelGain: $('slot-panel-gain'),
};
const g2d = el.canvas.getContext('2d');

// ---------------------------------------------------------------- state
let session = null;   // non-null while running (see start())
let busy = false;     // start/stop in progress

const clock = {
  // display time (server seconds) = perf/1000 + offset - VIS_LAG
  offset: null, target: null, lastPerf: 0,
};
const audioClock = { offset: null }; // ctx.currentTime - server t, smoothed

// time series: one entry per 4 ms step
const SERIES_CAP = 4096;
const series = {
  t: new Float64Array(SERIES_CAP), s1z: new Float32Array(SERIES_CAP),
  sil: new Float32Array(SERIES_CAP), pop: new Float32Array(SERIES_CAP),
  head: 0, len: 0,
};
let events = [];        // {t, kind, strength, hue, sat}
let s2marks = [];       // {t, value, z}
const lanes = [];       // kinds, in order of first appearance
const laneHue = {};
let lastServerT = null;

// signals driving colour and sound
const sig = { s1z: 0, fallback: 0, s2z: null, s2Perf: -1e9, lastPerf: null };
const bg = { hue: 220, val: 0.1, init: false };

// level hints
const level = { lowSince: null, clipUntil: 0 };

// cochlea ribbon ring (offscreen, one column per COL_DT)
const ribbon = document.createElement('canvas');
ribbon.width = RING; ribbon.height = COCH_N;
const rctx = ribbon.getContext('2d');
const colImg = rctx.createImageData(1, COCH_N);
let ribbonLastCol = null;

// ---------------------------------------------------------------- helpers
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const perfS = () => performance.now() / 1000;

function showError(msg) {
  el.error.textContent = msg;
  el.error.hidden = false;
}
function clearError() { el.error.hidden = true; el.error.textContent = ''; }

function setStatus(text, cls) {
  el.status.textContent = text;
  el.status.className = 'status' + (cls ? ' ' + cls : '');
}

function hsvToRgb(h, s, v) {
  h = ((h % 360) + 360) % 360;
  const c = v * s, x = c * (1 - Math.abs(((h / 60) % 2) - 1)), m = v - c;
  let r = 0, g = 0, b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  return [Math.round((r + m) * 255), Math.round((g + m) * 255), Math.round((b + m) * 255)];
}

function hashHue(kind) {
  let h = 2166136261;
  for (let i = 0; i < kind.length; i++) { h ^= kind.charCodeAt(i); h = Math.imul(h, 16777619); }
  return (h >>> 0) % 360;
}

function ensureLane(kind) {
  if (!(kind in laneHue)) {
    lanes.push(kind);
    laneHue[kind] = kind in KIND_HUE ? KIND_HUE[kind]
      : (hashHue(kind) + lanes.length * 137.5) % 360; // golden angle spread
  }
}
ensureLane('onset'); // Phase 1 always has this lane

/** Colour of one event: its own hue/sat if the server sent them, else the lane's. */
function eventColour(ev, light) {
  if (typeof ev.hue === 'number' && isFinite(ev.hue)) {
    const sat = typeof ev.sat === 'number' && isFinite(ev.sat) ? clamp(ev.sat, 0, 1) : 1;
    return `hsl(${ev.hue.toFixed(1)}, ${(sat * 100).toFixed(0)}%, ${light}%)`;
  }
  return `hsl(${laneHue[ev.kind]}, 100%, ${light}%)`;
}

// ---------------------------------------------------------------- canvas size
let W = 0, H = 0, DPR = 1;
function resize() {
  DPR = window.devicePixelRatio || 1;
  W = window.innerWidth; H = window.innerHeight;
  el.canvas.width = Math.round(W * DPR);
  el.canvas.height = Math.round(H * DPR);
  g2d.setTransform(DPR, 0, 0, DPR, 0, 0);
}
window.addEventListener('resize', resize);
resize();

// ---------------------------------------------------------------- audio graph
function buildAudio(ctx) {
  const master = ctx.createGain();
  master.gain.value = volumeToGain(+el.volume.value);
  master.connect(ctx.destination);

  // --- drone: sawtooth + sine an octave up -> lowpass -> AM -> level -> mute
  const droneMute = ctx.createGain();
  droneMute.gain.value = el.muteDrone.checked ? 0 : 1;
  droneMute.connect(master);

  const droneLevel = ctx.createGain();
  droneLevel.gain.value = 0;
  droneLevel.gain.setTargetAtTime(dbToGain(-28), ctx.currentTime, 0.5); // gentle fade-in
  droneLevel.connect(droneMute);

  const am = ctx.createGain();     // gain = 1 - d/2 + (d/2)·sin(2π f t)
  am.gain.value = 1;
  am.connect(droneLevel);

  const lp = ctx.createBiquadFilter();
  lp.type = 'lowpass'; lp.frequency.value = 600; lp.Q.value = 0.8;
  lp.connect(am);

  const saw = ctx.createOscillator();
  saw.type = 'sawtooth'; saw.frequency.value = DRONE_F0;
  const sawG = ctx.createGain(); sawG.gain.value = 0.5;
  saw.connect(sawG).connect(lp);

  const sub = ctx.createOscillator();
  sub.type = 'sine'; sub.frequency.value = DRONE_F0;
  const subG = ctx.createGain(); subG.gain.value = 0.6;
  sub.connect(subG).connect(lp);

  const oct = ctx.createOscillator();
  oct.type = 'sine'; oct.frequency.value = DRONE_F0 * 2;
  const octG = ctx.createGain(); octG.gain.value = 0.25;
  oct.connect(octG).connect(lp);

  const lfo = ctx.createOscillator();
  lfo.type = 'sine'; lfo.frequency.value = 25;
  const lfoDepth = ctx.createGain(); lfoDepth.gain.value = 0;
  lfo.connect(lfoDepth).connect(am.gain);

  // filtered noise for roughness
  const noiseBuf = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
  const nd = noiseBuf.getChannelData(0);
  for (let i = 0; i < nd.length; i++) nd[i] = Math.random() * 2 - 1;
  const noise = ctx.createBufferSource();
  noise.buffer = noiseBuf; noise.loop = true;
  const bp = ctx.createBiquadFilter();
  bp.type = 'bandpass'; bp.frequency.value = 1800; bp.Q.value = 1.2;
  const noiseG = ctx.createGain(); noiseG.gain.value = 0;
  noise.connect(bp).connect(noiseG).connect(droneLevel);

  // --- ticks bus
  const ticksMute = ctx.createGain();
  ticksMute.gain.value = el.muteTicks.checked ? 0 : 1;
  ticksMute.connect(master);

  const t0 = ctx.currentTime + 0.01;
  for (const o of [saw, sub, oct, lfo, noise]) o.start(t0);

  // shared short noise buffer for clicks
  const clickBuf = ctx.createBuffer(1, Math.round(ctx.sampleRate * 0.05), ctx.sampleRate);
  const cd = clickBuf.getChannelData(0);
  for (let i = 0; i < cd.length; i++) cd[i] = Math.random() * 2 - 1;

  return {
    master, droneMute, droneLevel, am, lp, lfo, lfoDepth, noiseG, ticksMute,
    oscs: [saw, sub, oct], sources: [saw, sub, oct, lfo, noise], clickBuf,
  };
}

function dbToGain(db) { return Math.pow(10, db / 20); }
function volumeToGain(pct) { const v = pct / 100; return v * v; }

/** Called once per server frame: retarget drone parameters (no clicks). */
function updateDrone(ctx, A, zDrive, s1z) {
  const now = ctx.currentTime, tau = 0.08;
  const k = clamp(zDrive, 0, 4) / 4;                 // 0 calm .. 1 surprised
  A.droneLevel.gain.setTargetAtTime(dbToGain(-28 + 18 * k), now, tau);
  for (const o of A.oscs) o.detune.setTargetAtTime(700 * k, now, tau); // up to +7 st
  A.lp.frequency.setTargetAtTime(500 + 2000 * k, now, tau);
  const r = clamp(s1z / 4, 0, 1);                    // roughness from S1
  const d = 0.8 * r;
  A.am.gain.setTargetAtTime(1 - d / 2, now, tau);
  A.lfoDepth.gain.setTargetAtTime(d / 2, now, tau);
  A.lfo.frequency.setTargetAtTime(20 + 20 * r, now, tau);
  A.noiseG.gain.setTargetAtTime(0.12 * r * r, now, tau);
}

/** One short tick, timbre by kind, pitch nudged by hue (one octave), volume by strength. */
function playTick(ctx, A, ev, when) {
  const vol = clamp(0.35 + 0.25 * Math.log2(Math.max(1, ev.strength)), 0.35, 1);
  const hasHue = typeof ev.hue === 'number' && isFinite(ev.hue);
  const pf = hasHue ? Math.pow(2, (((ev.hue % 360) + 360) % 360) / 360) : 1; // 1..2
  const out = ctx.createGain();
  out.gain.value = vol;
  out.connect(A.ticksMute);
  const stopAll = [];
  let end = when + 0.1;

  const env = (g, peak, attack, decay) => {
    g.gain.setValueAtTime(0, when);
    g.gain.linearRampToValueAtTime(peak, when + attack);
    g.gain.setTargetAtTime(0, when + attack, decay / 4);
  };

  switch (ev.kind) {
    case 'onset': { // woody click: pitched sine with fast drop + band-passed noise
      const o = ctx.createOscillator(); o.type = 'sine';
      const f = 520 * pf;
      o.frequency.setValueAtTime(f * 1.6, when);
      o.frequency.exponentialRampToValueAtTime(f, when + 0.015);
      const g = ctx.createGain(); env(g, 0.55, 0.001, 0.05);
      o.connect(g).connect(out); stopAll.push(o);
      const n = ctx.createBufferSource(); n.buffer = A.clickBuf;
      const bp = ctx.createBiquadFilter(); bp.type = 'bandpass';
      bp.frequency.value = 2200 * pf; bp.Q.value = 3;
      const ng = ctx.createGain(); env(ng, 0.5, 0.0005, 0.012);
      n.connect(bp).connect(ng).connect(out); stopAll.push(n);
      end = when + 0.12;
      break;
    }
    case 'note': { // bell: inharmonic partials, longer decay
      const f = 660 * pf;
      for (const [ratio, amp, dec] of [[1, 0.35, 0.9], [2.76, 0.18, 0.5], [5.4, 0.1, 0.25]]) {
        const o = ctx.createOscillator(); o.type = 'sine'; o.frequency.value = f * ratio;
        const g = ctx.createGain(); env(g, amp, 0.002, dec);
        o.connect(g).connect(out); stopAll.push(o);
      }
      end = when + 1.0;
      break;
    }
    case 'word': { // soft blip: gentle sine glide
      const o = ctx.createOscillator(); o.type = 'sine';
      const f = 440 * pf;
      o.frequency.setValueAtTime(f, when);
      o.frequency.exponentialRampToValueAtTime(f * 1.5, when + 0.06);
      const g = ctx.createGain(); env(g, 0.35, 0.008, 0.09);
      o.connect(g).connect(out); stopAll.push(o);
      end = when + 0.16;
      break;
    }
    case 'phoneme': { // short triangle chirp
      const o = ctx.createOscillator(); o.type = 'triangle';
      o.frequency.value = 900 * pf;
      const g = ctx.createGain(); env(g, 0.3, 0.002, 0.035);
      o.connect(g).connect(out); stopAll.push(o);
      end = when + 0.08;
      break;
    }
    default: { // generic click: high-passed noise burst, centre from kind hash or hue
      const n = ctx.createBufferSource(); n.buffer = A.clickBuf;
      const hp = ctx.createBiquadFilter(); hp.type = 'bandpass';
      hp.frequency.value = hasHue ? 2500 * pf : 1500 + 20 * laneHue[ev.kind]; hp.Q.value = 2;
      const g = ctx.createGain(); env(g, 0.6, 0.0005, 0.015);
      n.connect(hp).connect(g).connect(out); stopAll.push(n);
      end = when + 0.06;
      break;
    }
  }
  for (const s of stopAll) { s.start(when); s.stop(end); }
  stopAll[stopAll.length - 1].onended = () => out.disconnect();
}

// ---------------------------------------------------------------- start / stop
function moveControls(running) {
  if (running) {
    el.slotPanelToggle.appendChild(el.toggle);
    el.slotPanelGain.appendChild(el.gainRow);
  } else {
    el.slotStartToggle.appendChild(el.toggle);
    el.slotStartGain.appendChild(el.gainRow);
  }
  document.body.classList.toggle('running', running);
  el.start.hidden = running;
  el.panel.hidden = !running;
  el.toggle.textContent = running ? 'Διακοπή' : 'Έναρξη';
}

async function start() {
  if (busy || session) return;
  busy = true;
  el.toggle.disabled = true;
  clearError();
  const s = { ctx: null, stream: null, src: null, node: null, sink: null, ws: null,
              A: null, pending: new Float32Array(BATCH), fill: 0, open: false, closing: false };
  session = s;
  try {
    if (!window.AudioContext || !window.AudioWorkletNode) {
      throw new Error('Ο φυλλομετρητής δεν υποστηρίζει AudioWorklet. Δοκιμάστε μια πρόσφατη έκδοση Chrome ή Firefox.');
    }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Το μικρόφωνο δεν είναι διαθέσιμο. Ανοίξτε τη σελίδα μέσω http://localhost.');
    }
    try {
      s.ctx = new AudioContext({ sampleRate: FS, latencyHint: 'interactive' });
    } catch (e) {
      throw new Error('Δεν ήταν δυνατή η δημιουργία ήχου στα 48000 Hz.');
    }
    if (s.ctx.sampleRate !== FS) {
      throw new Error(`Ο ήχος λειτουργεί στα ${s.ctx.sampleRate} Hz αντί για 48000 Hz. ` +
        'Ρυθμίστε τη συσκευή ήχου στα 48 kHz και δοκιμάστε ξανά.');
    }
    // Resume within the user gesture, before any await that might lose it.
    const resumed = s.ctx.resume();

    try {
      s.stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false,
                 channelCount: 1 },
        video: false,
      });
    } catch (e) {
      throw new Error('Δεν δόθηκε πρόσβαση στο μικρόφωνο.');
    }
    if (session !== s) return; // stopped meanwhile
    await resumed;

    const trackRate = s.stream.getAudioTracks()[0]?.getSettings?.().sampleRate;
    if (trackRate && trackRate !== FS) {
      // Chrome resamples internally; Firefox refuses to connect (caught below).
      console.info('mic track rate', trackRate);
    }

    await s.ctx.audioWorklet.addModule(new URL('worklet.js', import.meta.url).href);
    if (session !== s) return;

    try {
      s.src = s.ctx.createMediaStreamSource(s.stream);
    } catch (e) {
      throw new Error('Το μικρόφωνο δεν λειτουργεί στα 48000 Hz. ' +
        'Ρυθμίστε τη συσκευή στα 48 kHz και δοκιμάστε ξανά.');
    }
    s.node = new AudioWorkletNode(s.ctx, 'kairos-capture',
      { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [1],
        channelCount: 1, channelCountMode: 'explicit', channelInterpretation: 'speakers' });
    s.node.port.onmessage = (e) => onQuantum(s, e.data);
    // Keep the worklet pulled by the graph, silently.
    s.sink = s.ctx.createGain(); s.sink.gain.value = 0;
    s.node.connect(s.sink).connect(s.ctx.destination);

    s.A = buildAudio(s.ctx);

    resetView();
    moveControls(true);
    setStatus('Σύνδεση με τον διακομιστή…');
    openSocket(s);
  } catch (e) {
    console.error(e);
    showError(e && e.message ? e.message : 'Σφάλμα κατά την έναρξη.');
    await teardown(s, false);
  } finally {
    busy = false;
    el.toggle.disabled = false;
  }
}

function openSocket(s) {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  let ws;
  try {
    ws = new WebSocket(`${proto}//${location.host}/ws`);
  } catch (e) {
    showError('Αδυναμία σύνδεσης με τον διακομιστή.');
    teardown(s, false);
    return;
  }
  ws.binaryType = 'arraybuffer';
  s.ws = ws;
  ws.onopen = () => {
    if (session !== s) { ws.close(); return; }
    s.open = true;
    ws.send(JSON.stringify({ type: 'start', fs: FS, gain_db: +el.gain.value }));
    setStatus('Συνδέθηκε', 'ok');
    // Start capture only now, so no sample is lost before the socket can take it.
    s.src.connect(s.node);
  };
  ws.onmessage = (e) => {
    if (typeof e.data !== 'string') return;
    let msg;
    try { msg = JSON.parse(e.data); } catch { return; }
    onServerMessage(s, msg);
  };
  ws.onerror = () => { /* onclose follows with details */ };
  ws.onclose = (e) => {
    if (session !== s || s.closing) return;
    const why = s.open ? 'Η σύνδεση με τον διακομιστή έκλεισε.'
                       : 'Αδυναμία σύνδεσης με τον διακομιστή.';
    showError(why + (e.reason ? ` (${e.reason})` : ''));
    teardown(s, false);
  };
}

/** Main-thread batching: 128-sample quanta in, exactly 480-sample messages out. */
function onQuantum(s, block) {
  if (!s.open || s.closing || session !== s) return;
  let i = 0;
  while (i < block.length) {
    const n = Math.min(BATCH - s.fill, block.length - i);
    s.pending.set(block.subarray(i, i + n), s.fill);
    s.fill += n; i += n;
    if (s.fill === BATCH) {
      sendPcm(s, s.pending);
      s.pending = new Float32Array(BATCH);
      s.fill = 0;
    }
  }
}

function sendPcm(s, buf) {
  if (s.ws.readyState !== WebSocket.OPEN) return;
  if (LITTLE_ENDIAN) {
    s.ws.send(buf.buffer);
  } else {
    const dv = new DataView(new ArrayBuffer(buf.length * 4));
    for (let i = 0; i < buf.length; i++) dv.setFloat32(i * 4, buf[i], true);
    s.ws.send(dv.buffer);
  }
}

async function stop() {
  const s = session;
  if (!s || busy) return;
  busy = true;
  try {
    if (s.ws && s.ws.readyState === WebSocket.OPEN) {
      s.closing = true;
      try { s.ws.send(JSON.stringify({ type: 'stop' })); } catch { /* ignore */ }
    }
    await teardown(s, true);
    setStatus('Αποσυνδέθηκε');
  } finally {
    busy = false;
  }
}

/** Release everything: socket, mic tracks, audio graph. Returns UI to the start state. */
async function teardown(s, userStop) {
  s.closing = true;
  s.open = false;
  if (s.ws) {
    try { s.ws.close(1000, userStop ? 'stop' : ''); } catch { /* ignore */ }
  }
  if (s.node) { s.node.port.onmessage = null; try { s.node.disconnect(); } catch { /* */ } }
  if (s.src) { try { s.src.disconnect(); } catch { /* */ } }
  if (s.stream) for (const tr of s.stream.getTracks()) tr.stop();
  s.pending = null;
  if (s.ctx && s.ctx.state !== 'closed') {
    try { await s.ctx.close(); } catch { /* ignore */ }
  }
  if (session === s) session = null;
  moveControls(false);
  level.lowSince = null; level.clipUntil = 0;
  el.levelHint.hidden = true;
}

el.toggle.addEventListener('click', () => { if (session) stop(); else start(); });

// ---------------------------------------------------------------- controls
let lastGainSent = 0;
function sendGain(force) {
  const v = +el.gain.value;
  el.gainVal.textContent = `${v > 0 ? '+' : ''}${v} dB`;
  const s = session;
  if (!s || !s.open) return;
  const now = performance.now();
  if (!force && now - lastGainSent < 80) return;
  lastGainSent = now;
  s.ws.send(JSON.stringify({ type: 'gain', gain_db: v }));
}
el.gain.addEventListener('input', () => sendGain(false));

const elTheta = document.getElementById('theta');
const elThetaVal = document.getElementById('theta-val');
function sendTheta() {
  elThetaVal.textContent = elTheta.value;
  const s = session;
  if (s && s.open) s.ws.send(JSON.stringify({ type: 'theta', value: +elTheta.value }));
}
elTheta.addEventListener('input', sendTheta);
el.gain.addEventListener('change', () => sendGain(true));

el.volume.addEventListener('input', () => {
  el.volumeVal.textContent = `${el.volume.value}%`;
  const s = session;
  if (s && s.A) s.A.master.gain.setTargetAtTime(volumeToGain(+el.volume.value), s.ctx.currentTime, 0.03);
});
el.muteDrone.addEventListener('change', () => {
  const s = session;
  if (s && s.A) s.A.droneMute.gain.setTargetAtTime(el.muteDrone.checked ? 0 : 1, s.ctx.currentTime, 0.05);
});
el.muteTicks.addEventListener('change', () => {
  const s = session;
  if (s && s.A) s.A.ticksMute.gain.setTargetAtTime(el.muteTicks.checked ? 0 : 1, s.ctx.currentTime, 0.02);
});

// ---------------------------------------------------------------- server messages
function resetView() {
  clock.offset = null; clock.target = null;
  audioClock.offset = null;
  series.head = 0; series.len = 0;
  events = []; s2marks = [];
  lastServerT = null;
  sig.s1z = 0; sig.fallback = 0; sig.s2z = null; sig.s2Perf = -1e9; sig.lastPerf = null;
  rctx.clearRect(0, 0, RING, COCH_N);
  ribbonLastCol = null;
  el.model.textContent = '';
}

function onServerMessage(s, msg) {
  switch (msg.type) {
    case 'hello':
      el.model.textContent = `μοντέλο: ${msg.model ?? '—'}` +
        (typeof msg.theta === 'number' ? ` · θ ρύθμισης = ${msg.theta}` : '');
      sendTheta();                      // the slider's value applies to the session
      break;
    case 'frame':
      onFrame(s, msg);
      break;
    case 'error':
      showError(`Σφάλμα διακομιστή: ${msg.message ?? ''}`);
      break;
    default:
      break;
  }
}

function onFrame(s, f) {
  const t = +f.t;
  if (!isFinite(t)) return;
  const stepS = (+f.step_ms || 4) / 1000;
  const p = perfS();

  // Server time jumped backwards or far ahead: restart the timeline.
  if (lastServerT !== null && (t < lastServerT - 0.5 || t > lastServerT + 2)) {
    const keepModel = el.model.textContent;
    resetView();
    el.model.textContent = keepModel;
  }
  lastServerT = t;

  // --- scroll clock: target offset = server t - local arrival time.
  // EMA over arrivals; rAF slews the displayed offset toward it slowly.
  const sample = t - p;
  if (clock.target === null) { clock.target = sample; clock.offset = sample; }
  else clock.target += 0.05 * (sample - clock.target);

  // --- audio clock: same idea on the AudioContext timeline.
  const aSample = s.ctx.currentTime - t;
  if (audioClock.offset === null) audioClock.offset = aSample;
  else audioClock.offset += 0.05 * (aSample - audioClock.offset);

  // --- per-step series
  const s1z = Array.isArray(f.s1z) ? f.s1z : [];
  const n = s1z.length;
  for (let i = 0; i < n; i++) {
    const k = series.head;
    series.t[k] = t - (n - 1 - i) * stepS;
    series.s1z[k] = +s1z[i] || 0;
    series.sil[k] = Array.isArray(f.sil) ? (+f.sil[i] || 0) : 0;
    series.pop[k] = Array.isArray(f.pop) ? (+f.pop[i] || 0) : 0;
    series.head = (k + 1) % SERIES_CAP;
    if (series.len < SERIES_CAP) series.len++;
  }

  // --- signals: latest S1, smoothed S1 fallback, held S2
  if (n > 0) {
    const last = +s1z[n - 1] || 0;
    let mean = 0; for (let i = 0; i < n; i++) mean += +s1z[i] || 0; mean /= n;
    sig.s1z = last;
    const dt = sig.lastPerf === null ? n * stepS : clamp(p - sig.lastPerf, 0, 0.5);
    sig.fallback += (1 - Math.exp(-dt / FALLBACK_TAU)) * (mean - sig.fallback);
    sig.lastPerf = p;
  }
  if (f.s2 && typeof f.s2 === 'object' && isFinite(+f.s2.z)) {
    sig.s2z = +f.s2.z; sig.s2Perf = p;
    s2marks.push({ t: +f.s2.t || t, value: +f.s2.value || 0, z: +f.s2.z });
  }

  // --- cochlea column
  if (Array.isArray(f.coch) && f.coch.length > 0) writeCochColumn(t, f.coch);

  // --- events: store for drawing, schedule sound
  if (Array.isArray(f.events)) {
    let played = 0;
    for (const e of f.events) {
      if (!e || typeof e.kind !== 'string') continue;
      const ev = {
        t: isFinite(+e.t) ? +e.t : t, kind: e.kind,
        strength: Math.max(1, +e.strength || 1),
        hue: typeof e.hue === 'number' ? e.hue : undefined,
        sat: typeof e.sat === 'number' ? e.sat : undefined,
      };
      ensureLane(ev.kind);
      events.push(ev);
      if (s.A && played < 8) {
        const nowA = s.ctx.currentTime;
        const when = Math.max(nowA + 0.005, ev.t + audioClock.offset + AUDIO_LAG);
        if (when < nowA + 0.25) { playTick(s.ctx, s.A, ev, when); played++; }
      }
    }
  }

  // --- drone + level
  if (s.A) updateDrone(s.ctx, s.A, driveZ(p), sig.s1z);
  if (isFinite(+f.level_db)) updateLevel(+f.level_db, p);
}

/** S2 z if one arrived recently, else the smoothed S1 fallback. */
function driveZ(p) {
  return sig.s2z !== null && p - sig.s2Perf < S2_HOLD ? sig.s2z : sig.fallback;
}

function updateLevel(db, p) {
  const pct = clamp((db + 80) / 80, 0, 1) * 100;
  el.meterBar.style.width = `${pct.toFixed(1)}%`;
  el.meterBar.style.background = db > CLIP_DB ? '#e84a3a' : db > -12 ? '#e8c23a' : '#36c06b';
  el.levelVal.textContent = `${db.toFixed(1)} dBFS`;
  if (db < LOW_LEVEL_DB) { if (level.lowSince === null) level.lowSince = p; }
  else level.lowSince = null;
  if (db > CLIP_DB) level.clipUntil = p + 1.5;

  let text = '', clip = false;
  if (p < level.clipUntil) { text = 'Υπερφόρτωση εισόδου: μειώστε την ενίσχυση.'; clip = true; }
  else if (level.lowSince !== null && p - level.lowSince >= LOW_LEVEL_S) {
    text = 'Πολύ χαμηλή στάθμη εισόδου: αυξήστε την ενίσχυση ή ελέγξτε το μικρόφωνο.';
  }
  el.levelHint.textContent = text;
  el.levelHint.hidden = !text;
  el.levelHint.classList.toggle('clip', clip);
}

/** Paint one column per COL_DT into the ring; repeat the column to fill small gaps. */
function writeCochColumn(t, coch) {
  const col = Math.floor(t / COL_DT);
  const d = colImg.data;
  for (let i = 0; i < COCH_N; i++) {
    const v = clamp(+coch[Math.min(i, coch.length - 1)] || 0, 0, 1);
    const y = COCH_N - 1 - i;           // low frequencies at the bottom
    const o = y * 4;
    // dark teal -> cyan -> near white
    d[o] = Math.round(40 + 215 * v * v);
    d[o + 1] = Math.round(120 + 135 * v);
    d[o + 2] = Math.round(170 + 85 * v);
    d[o + 3] = Math.round(255 * Math.sqrt(v));
  }
  let from = ribbonLastCol === null ? col : ribbonLastCol + 1;
  if (col - from > 25) {                  // long gap: blank the skipped columns
    for (let c = Math.max(from, col - RING); c < col - 25; c++) {
      rctx.clearRect(((c % RING) + RING) % RING, 0, 1, COCH_N);
    }
    from = col - 25;
  }
  if (from > col) from = col;             // same column again: overwrite it
  for (let c = from; c <= col; c++) {
    const x = ((c % RING) + RING) % RING;
    rctx.putImageData(colImg, x, 0);
  }
  ribbonLastCol = Math.max(ribbonLastCol ?? col, col);
}

// ---------------------------------------------------------------- render loop
function frameLoop() {
  requestAnimationFrame(frameLoop);
  const p = perfS();
  const dt = clamp(p - (clock.lastPerf || p), 0, 0.1);
  clock.lastPerf = p;

  // Slew the displayed offset toward its target by at most 3 % of real time,
  // so the scroll speed stays smooth whatever the arrival jitter.
  if (clock.target !== null) {
    const diff = clock.target - clock.offset;
    if (Math.abs(diff) > 0.5) clock.offset = clock.target;
    else clock.offset += clamp(diff, -0.03 * dt, 0.03 * dt);
  }
  const displayNow = clock.offset === null ? null : p + clock.offset - VIS_LAG;

  drawBackground(dt, p);
  if (displayNow !== null) {
    drawRibbon(displayNow);
    drawLanes(displayNow);
    drawTraces(displayNow);
    prune(displayNow);
  }
  drawNowLine();
}

function drawBackground(dt, p) {
  const z = session ? clamp(driveZ(p), 0, 4) : 0;
  const s1 = session ? clamp(sig.s1z, 0, 6) : 0;
  const hueT = 220 + 140 * (z / 4);          // 220 blue -> 280 purple -> 360 red
  const valT = 0.10 + 0.07 * (s1 / 6);
  const a = 1 - Math.exp(-dt / BG_TAU);
  if (!bg.init) { bg.hue = hueT; bg.val = valT; bg.init = true; }
  else { bg.hue += a * (hueT - bg.hue); bg.val += a * (valT - bg.val); }
  const [r, g, b] = hsvToRgb(bg.hue, 0.65, bg.val);
  g2d.fillStyle = `rgb(${r},${g},${b})`;
  g2d.fillRect(0, 0, W, H);
}

const pxPerSec = () => (W * NOW_FRAC) / HISTORY_S;
const xOf = (t, now) => W * NOW_FRAC - (now - t) * pxPerSec();

function drawRibbon(now) {
  if (ribbonLastCol === null) return;
  const top = H * 0.08, h = H * 0.84;
  const endCol = Math.min(now / COL_DT, ribbonLastCol + 1);
  const startCol = Math.max((now - HISTORY_S) / COL_DT, ribbonLastCol + 1 - RING);
  if (endCol <= startCol) return;
  g2d.save();
  g2d.globalAlpha = 0.28;
  g2d.imageSmoothingEnabled = true;
  let c = startCol;
  while (c < endCol - 1e-6) {
    const base = Math.floor(c / RING) * RING;
    const segEnd = Math.min(endCol, base + RING);
    const sx = c - base, sw = segEnd - c;
    const dx = xOf(c * COL_DT, now), dw = sw * COL_DT * pxPerSec();
    g2d.drawImage(ribbon, sx, 0, sw, COCH_N, dx, top, dw + 0.5, h);
    c = segEnd;
  }
  g2d.restore();
}

function laneGeom(i) {
  const top = H * 0.14, bottom = H * 0.60;
  const n = Math.max(1, lanes.length);
  const lh = (bottom - top) / n;
  return { y0: top + i * lh, h: lh };
}

function drawLanes(now) {
  g2d.save();
  g2d.font = '12px system-ui, sans-serif';
  g2d.textBaseline = 'top';
  for (let i = 0; i < lanes.length; i++) {
    const { y0, h } = laneGeom(i);
    g2d.fillStyle = 'rgba(255,255,255,0.035)';
    g2d.fillRect(0, y0 + 2, W * NOW_FRAC, h - 4);
    g2d.fillStyle = `hsla(${laneHue[lanes[i]]}, 100%, 70%, 0.8)`;
    g2d.fillText(KIND_LABEL[lanes[i]] ?? lanes[i], 10, y0 + 6);
  }
  const laneIdx = {};
  lanes.forEach((k, i) => { laneIdx[k] = i; });
  for (const ev of events) {
    if (ev.t > now) continue;                 // not yet at "now"
    const x = xOf(ev.t, now);
    if (x < -10) continue;
    const { y0, h } = laneGeom(laneIdx[ev.kind]);
    const k = clamp(Math.log2(ev.strength) / 3, 0, 1); // strength 1..8 -> 0..1
    const th = (h - 8) * (0.35 + 0.65 * k);
    const cy = y0 + h / 2;
    const age = now - ev.t;
    const glow = age < 0.3 ? 1 - age / 0.3 : 0;
    g2d.fillStyle = eventColour(ev, 50 + 15 * k + 20 * glow);
    if (glow > 0) {
      g2d.shadowColor = eventColour(ev, 65);
      g2d.shadowBlur = 24 * glow;
    } else {
      g2d.shadowBlur = 0;
    }
    const w = 2 + 2 * glow;
    g2d.fillRect(x - w / 2, cy - th / 2, w, th);
  }
  g2d.restore();
}

function drawTraces(now) {
  const top = H * 0.66, bottom = H * 0.92;
  const yOf = (z) => bottom - (clamp(z, -2, 6) + 2) / 8 * (bottom - top);
  g2d.save();
  // zero line + label
  g2d.strokeStyle = 'rgba(255,255,255,0.12)';
  g2d.lineWidth = 1;
  g2d.beginPath(); g2d.moveTo(0, yOf(0)); g2d.lineTo(W * NOW_FRAC, yOf(0)); g2d.stroke();
  g2d.font = '12px system-ui, sans-serif';
  g2d.fillStyle = 'rgba(255,255,255,0.55)';
  g2d.textBaseline = 'bottom';
  g2d.fillText('έκπληξη S1', 10, top + 2);
  if (s2marks.length) {
    g2d.fillStyle = 'rgba(255,215,120,0.8)';
    g2d.fillText('◆ έκπληξη S2', 100, top + 2);
  }

  // S1 trace, dimmed where silence is likely
  if (series.len > 1) {
    g2d.lineWidth = 1.4;
    g2d.lineJoin = 'round';
    const start = (series.head - series.len + SERIES_CAP) % SERIES_CAP;
    let prevX = null, prevY = null;
    for (let j = 0; j < series.len; j++) {
      const k = (start + j) % SERIES_CAP;
      const t = series.t[k];
      if (t > now) break;
      const x = xOf(t, now);
      const y = yOf(series.s1z[k]);
      if (x >= -2 && prevX !== null) {
        const a = 0.9 - 0.6 * clamp(series.sil[k], 0, 1);
        g2d.strokeStyle = `rgba(235,240,255,${a.toFixed(2)})`;
        g2d.beginPath(); g2d.moveTo(prevX, prevY); g2d.lineTo(x, y); g2d.stroke();
      }
      prevX = x; prevY = y;
    }
  }

  // S2 marks: diamonds at their z
  g2d.fillStyle = 'rgba(255,215,120,0.95)';
  for (const m of s2marks) {
    if (m.t > now) continue;
    const x = xOf(m.t, now), y = yOf(m.z);
    if (x < -6) continue;
    g2d.beginPath();
    g2d.moveTo(x, y - 5); g2d.lineTo(x + 4, y); g2d.lineTo(x, y + 5); g2d.lineTo(x - 4, y);
    g2d.closePath(); g2d.fill();
  }
  g2d.restore();
}

function drawNowLine() {
  const x = W * NOW_FRAC;
  g2d.strokeStyle = 'rgba(255,255,255,0.25)';
  g2d.lineWidth = 1;
  g2d.beginPath(); g2d.moveTo(x, H * 0.1); g2d.lineTo(x, H * 0.94); g2d.stroke();
}

function prune(now) {
  const cutoff = now - HISTORY_S - 1;
  if (events.length && events[0].t < cutoff) events = events.filter((e) => e.t >= cutoff);
  if (s2marks.length && s2marks[0].t < cutoff) s2marks = s2marks.filter((m) => m.t >= cutoff);
}

requestAnimationFrame(frameLoop);
