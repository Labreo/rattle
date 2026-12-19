// Streams accelerometer rows and on-phone sound features to the Rattle server.
const $ = (id) => document.getElementById(id);
const GRAVITY_ALPHA = 0.05;   // low-pass factor for the gravity estimate
const SEND_ACCEL_MS = 250;
const SEND_SOUND_MS = 500;

let ws = null;
let rows = [];
let gravity = null;
let sampleTimes = [];
let wakeLock = null;

function problem(text) {
  $("problem").textContent = text;
  $("problem").hidden = !text;
}

// Chrome gives a plain http page no motion events and no microphone, without any error.
if (!window.isSecureContext) {
  problem(`Chrome is blocking the sensors on this address. Open chrome://flags/#unsafely-treat-insecure-origin-as-secure, add ${location.origin}, choose Enabled, tap Relaunch, then open this page again.`);
  $("start").disabled = true;
}

function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/phone`);
  ws.onopen = () => { $("conn").textContent = "online"; $("conn").className = "ok"; };
  ws.onclose = () => { $("conn").textContent = "offline"; $("conn").className = "bad"; setTimeout(connect, 1000); };
}

function send(msg) {
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(msg));
}

function onMotion(e) {
  const a = e.accelerationIncludingGravity;
  if (!a || a.x === null) return;
  // Event time, not handler time (a busy page delays handlers), on an epoch clock so a
  // page reload does not restart the timebase from zero.
  const t = performance.timeOrigin + e.timeStamp;
  if (!gravity) gravity = [a.x, a.y, a.z];
  gravity = gravity.map((g, i) => g + GRAVITY_ALPHA * ([a.x, a.y, a.z][i] - g));
  rows.push([t, a.x, a.y, a.z, gravity[0], gravity[1], gravity[2]]);
  sampleTimes.push(performance.now());
}

async function keepAwake() {
  try {
    wakeLock = await navigator.wakeLock.request("screen");
    $("wake").textContent = "yes";
    wakeLock.addEventListener("release", () => { $("wake").textContent = "no"; });
  } catch (err) {
    $("wake").textContent = "no (" + err.name + ")";
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && $("start").disabled) keepAwake();
});

$("start").onclick = async () => {
  if (typeof DeviceMotionEvent !== "undefined" && DeviceMotionEvent.requestPermission) {
    await DeviceMotionEvent.requestPermission();
  }
  window.addEventListener("devicemotion", onMotion);
  connect();
  keepAwake();
  $("start").disabled = true;
  $("place").disabled = false;
  $("mic").disabled = false;
  setInterval(() => { if (rows.length) { send({ type: "accel", rows }); rows = []; } }, SEND_ACCEL_MS);
  setInterval(() => {
    const cutoff = performance.now() - 1000;
    sampleTimes = sampleTimes.filter((t) => t >= cutoff);
    $("rate").textContent = sampleTimes.length;
  }, 500);
  setTimeout(() => {
    if (!gravity) problem("No motion readings from this phone. In Chrome, check Settings, Site settings, Motion sensors, then reload.");
  }, 3000);
  setInterval(pollStatus, 1000);
};

$("place").onclick = () => send({ type: "place" });

async function pollStatus() {
  try {
    const s = await (await fetch("/status")).json();
    $("placed").textContent = s.placed ? "yes" : "no";
    $("drift").textContent = s.placed ? `${s.drift_deg}°${s.phone_moved ? " (moved)" : ""}` : "-";
    $("drift").className = s.phone_moved ? "bad" : "";
  } catch (_) { /* server restarting */ }
}

$("mic").onclick = async () => {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
  } catch (err) {
    problem(`Microphone did not start: ${err.name}. Allow it for this page, then tap again.`);
    return;
  }
  const ctx = new AudioContext();
  const analyser = ctx.createAnalyser();
  analyser.fftSize = 16384; // about 2.9 Hz per bin at 48 kHz, fine enough for the aliasing check
  analyser.smoothingTimeConstant = 0.5;
  ctx.createMediaStreamSource(stream).connect(analyser);
  const freq = new Float32Array(analyser.frequencyBinCount);
  const wave = new Float32Array(analyser.fftSize);
  const binHz = ctx.sampleRate / analyser.fftSize;
  $("mic").disabled = true;

  setInterval(() => {
    analyser.getFloatFrequencyData(freq);   // dB per bin
    analyser.getFloatTimeDomainData(wave);
    const peaks = [];
    const first = Math.ceil(20 / binHz);    // ignore below 20 Hz
    for (let i = Math.max(first, 1); i < freq.length - 1; i++) {
      if (freq[i] > freq[i - 1] && freq[i] >= freq[i + 1] && isFinite(freq[i])) {
        peaks.push([+(i * binHz).toFixed(1), +Math.pow(10, freq[i] / 20).toExponential(3)]);
      }
    }
    peaks.sort((p, q) => q[1] - p[1]);
    const top = peaks.slice(0, 3);
    let sum = 0;
    for (const v of wave) sum += v * v;
    const level = 20 * Math.log10(Math.sqrt(sum / wave.length) || 1e-9);
    $("peaks").textContent = top.map((p) => p[0]).join(", ") || "-";
    $("level").textContent = level.toFixed(1);
    send({ type: "sound", peaks: top, level_dbfs: +level.toFixed(1), bin_hz: +binHz.toFixed(3) });
  }, SEND_SOUND_MS);
};
