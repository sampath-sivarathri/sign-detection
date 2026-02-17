const videoEl = document.getElementById("video");
const canvasEl = document.getElementById("overlay");
const canvasCtx = canvasEl.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const captureBtn = document.getElementById("captureBtn");
const labelSelect = document.getElementById("labelSelect");

const gestureEl = document.getElementById("gesture");
const handednessEl = document.getElementById("handedness");
const confidenceEl = document.getElementById("confidence");
const statusPill = document.getElementById("statusPill");

let stream = null;
let running = false;
let predictLoopTimer = null;
let lastPredictTs = null;
let smoothedReqFps = null;
let modelReady = false;

function setStatus(text, kind) {
  statusPill.textContent = text;
  statusPill.classList.remove("ok", "bad");
  if (kind) statusPill.classList.add(kind);
}

function getCookie(name) {
  const value = `; ${document.cookie}`;
  const parts = value.split(`; ${name}=`);
  if (parts.length === 2) return parts.pop().split(";").shift();
  return null;
}

function resizeCanvasToVideo() {
  const w = videoEl.videoWidth || 1280;
  const h = videoEl.videoHeight || 720;
  if (canvasEl.width !== w) canvasEl.width = w;
  if (canvasEl.height !== h) canvasEl.height = h;
}

function clearOverlay() {
  canvasCtx.save();
  canvasCtx.setTransform(1, 0, 0, 1, 0, 0);
  canvasCtx.clearRect(0, 0, canvasEl.width, canvasEl.height);
  canvasCtx.restore();
}

function frameToDataUrl(quality = 0.7) {
  resizeCanvasToVideo();
  canvasCtx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);
  return canvasEl.toDataURL("image/jpeg", quality);
}

function updateRequestFps(ts) {
  if (lastPredictTs == null) {
    lastPredictTs = ts;
    return null;
  }
  const dt = Math.max(1, ts - lastPredictTs);
  lastPredictTs = ts;
  const fps = 1000 / dt;
  smoothedReqFps = smoothedReqFps == null ? fps : smoothedReqFps * 0.9 + fps * 0.1;
  return Math.round(smoothedReqFps);
}

async function postJson(url, body) {
  const csrftoken = getCookie("csrftoken");
  const res = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(csrftoken ? { "X-CSRFToken": csrftoken } : {}),
    },
    body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg = data?.error || `Request failed (${res.status})`;
    throw new Error(msg);
  }
  return data;
}

async function fetchModelStatus() {
  const res = await fetch("/api/model/status/");
  return await res.json().catch(() => ({}));
}

function setLabelOptions(classes) {
  if (!labelSelect) return;
  if (!Array.isArray(classes) || classes.length === 0) return;
  labelSelect.innerHTML = "";
  for (const c of classes) {
    const opt = document.createElement("option");
    opt.textContent = String(c);
    opt.value = String(c);
    labelSelect.appendChild(opt);
  }
}

async function start() {
  setStatus("Requesting camera…", null);
  startBtn.disabled = true;
  stopBtn.disabled = true;
  captureBtn.disabled = true;

  try {
    const status = await fetchModelStatus();
    if (status?.classes) setLabelOptions(status.classes);
    modelReady = Boolean(status?.model_exists);
    if (!modelReady) setStatus("Model missing: capture data then run python train_cnn.py", "bad");

    stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
    videoEl.srcObject = stream;
    await videoEl.play();

    running = true;
    stopBtn.disabled = false;
    captureBtn.disabled = false;
    if (modelReady) setStatus("Camera running", "ok");

    if (modelReady) {
      const intervalMs = 180;
      const loop = async () => {
        if (!running) return;
        try {
          const image = frameToDataUrl(0.65);
          const resp = await postJson("/api/predict/", { image });

          if (resp && resp.ok === false) {
            setStatus(resp.error || "Model error", "bad");
            gestureEl.textContent = "—";
            confidenceEl.textContent = "—";
            return;
          }

          gestureEl.textContent = resp.label ?? "—";
          handednessEl.textContent = "—";
          confidenceEl.textContent =
            typeof resp.confidence === "number" ? resp.confidence.toFixed(2) : "—";

          const fps = updateRequestFps(performance.now());
          setStatus(fps ? `Detecting (${fps} fps)` : "Detecting", "ok");
        } catch (e) {
          setStatus(String(e.message || e), "bad");
        } finally {
          predictLoopTimer = window.setTimeout(loop, intervalMs);
        }
      };
      loop();
    }
  } catch (err) {
    console.error(err);
    setStatus("Camera error (see console)", "bad");
    startBtn.disabled = false;
    stopBtn.disabled = true;
    captureBtn.disabled = true;
  }
}

async function stop() {
  stopBtn.disabled = true;
  startBtn.disabled = false;
  captureBtn.disabled = true;
  setStatus("Stopped", null);

  gestureEl.textContent = "—";
  handednessEl.textContent = "—";
  confidenceEl.textContent = "—";
  running = false;

  try {
    if (predictLoopTimer) {
      window.clearTimeout(predictLoopTimer);
      predictLoopTimer = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
  } finally {
    clearOverlay();
  }
}

startBtn.addEventListener("click", () => void start());
stopBtn.addEventListener("click", () => void stop());
videoEl.addEventListener("loadedmetadata", () => resizeCanvasToVideo());

captureBtn.addEventListener("click", async () => {
  try {
    captureBtn.disabled = true;
    const image = frameToDataUrl(0.85);
    const label = labelSelect.value;
    const resp = await postJson("/api/collect/", { image, label });
    setStatus(`Saved: ${resp.label}`, "ok");
  } catch (e) {
    setStatus(String(e.message || e), "bad");
  } finally {
    captureBtn.disabled = false;
  }
});

setStatus("Ready", null);

