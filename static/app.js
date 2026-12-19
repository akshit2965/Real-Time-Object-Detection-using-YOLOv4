'use strict';
const $ = (id) => document.getElementById(id);
const video = $('camera');
const result = $('result');
const context = result.getContext('2d');
const capture = document.createElement('canvas');
let stream = null;
let generation = 0;
let controller = null;
let live = false;
let requestingCamera = false;
let overlayTimer = null;
let latestDetection = null;
let retryDelay = 0;
const captureContext = capture.getContext('2d');

function message(text, error = false) {
  $('message').textContent = text;
  $('message').classList.toggle('error', error);
}
function stopCamera(announce = true) {
  // Freeze the current preview only when stopping; live video never waits for inference.
  if (live && video.readyState >= 2 && video.videoWidth) {
    const snapshot = latestDetection || {width: video.videoWidth, height: video.videoHeight, detections: []};
    paint(video, snapshot);
  }
  generation++;
  live = false;
  clearTimeout(overlayTimer);
  latestDetection = null;
  if (controller) controller.abort();
  if (stream) stream.getTracks().forEach((track) => track.stop());
  stream = null;
  video.srcObject = null;
  video.hidden = true;
  result.classList.remove('overlay');
  $('start').hidden = false;
  $('start').disabled = requestingCamera;
  $('stop').hidden = true;
  $('state').textContent = 'Stopped';
  if (announce) message('Camera stopped. The last processed frame stays visible.');
}
function resetResults() {
  $('count').textContent = '0';
  $('timing').textContent = 'Waiting for a frame';
  $('detections').replaceChildren();
}
function paint(source, data) {
  result.width = data.width;
  result.height = data.height;
  if (source) context.drawImage(source, 0, 0, data.width, data.height);
  context.lineWidth = Math.max(2, data.width / 350);
  context.font = `600 ${Math.max(14, data.width / 45)}px system-ui`;
  for (const item of data.detections) {
    const [x, y, width, height] = item.box;
    const label = `${item.label} ${Math.round(item.confidence * 100)}%`;
    const labelHeight = Math.max(24, data.width / 32);
    const labelWidth = Math.min(data.width, context.measureText(label).width + 12);
    const labelX = Math.min(x, data.width - labelWidth);
    const labelY = Math.max(labelHeight, y);
    context.strokeStyle = '#c0f57a';
    context.strokeRect(x, y, width, height);
    context.fillStyle = '#c0f57a';
    context.fillRect(labelX, labelY - labelHeight, labelWidth, labelHeight);
    context.fillStyle = '#13200b';
    context.fillText(label, labelX + 6, labelY - 6);
  }
}
function draw(source, data, roundTrip) {
  paint(live ? null : source, data);
  if (live) {
    latestDetection = data;
    clearTimeout(overlayTimer);
    // Hide obsolete boxes if the next response is delayed by the network.
    overlayTimer = setTimeout(() => {
      context.clearRect(0, 0, result.width, result.height);
      latestDetection = null;
    }, 1500);
  }
  result.hidden = false;
  $('placeholder').hidden = true;
  $('dimensions').textContent = `${data.width} × ${data.height}`;
  $('count').textContent = String(data.detections.length);
  $('timing').textContent = live
    ? `${data.inference_ms} ms inference · ${roundTrip} ms response · YOLOv4-tiny`
    : `${data.inference_ms} ms inference time · YOLOv4`;
  $('detections').replaceChildren();
  if (!data.detections.length) {
    const item = document.createElement('li');
    item.className = 'empty';
    item.textContent = 'No objects above this threshold.';
    $('detections').append(item);
  }
  for (const item of data.detections) {
    const row = document.createElement('li');
    const name = document.createElement('span');
    name.textContent = item.label;
    const score = document.createElement('span');
    score.textContent = `${Math.round(item.confidence * 100)}%`;
    row.append(name, score);
    $('detections').append(row);
  }
}
async function infer(blob, source, token) {
  if (token !== generation) return;
  const body = new FormData();
  body.append('image', blob, 'frame.jpg');
  body.append('confidence', Number($('confidence').value) / 100);
  body.append('mode', live ? 'camera' : 'image');
  const started = performance.now();
  const requestController = new AbortController();
  controller = requestController;
  const timeout = setTimeout(() => requestController.abort(), 240000);
  try {
    const response = await fetch('/api/detect', {method: 'POST', body, signal: requestController.signal});
    // Hosting errors may return HTML or plain text instead of API JSON.
    const data = await response.json().catch(() => ({}));
    if (response.status === 413) throw new Error('Choose an image of 4 MB or smaller.');
    if (!response.ok) throw new Error(data.error || `Detection failed (${response.status}).`);
    if (token !== generation) return;
    draw(source, data, Math.round(performance.now() - started));
    retryDelay = 0;
    $('state').textContent = live ? 'Live detection' : 'Complete';
    message(live ? 'Live preview with fast detection. Press Stop camera to end.' : 'Image processed. Choose another image or start your camera.');
  } catch (error) {
    if (token !== generation) return;
    retryDelay = Math.min(8000, Math.max(1000, retryDelay * 2));
    $('state').textContent = 'Try again';
    message(error.name === 'AbortError' ? 'The server took too long to respond. Try again.' : error.message, true);
  } finally {
    clearTimeout(timeout);
    if (controller === requestController) controller = null;
  }
}
async function cameraLoop(token) {
  if (!live || token !== generation) return;
  const started = performance.now();
  try {
    if (video.readyState >= 2 && video.videoWidth) {
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      const width = Math.round(video.videoWidth * scale);
      const height = Math.round(video.videoHeight * scale);
      if (capture.width !== width || capture.height !== height) {
        capture.width = width;
        capture.height = height;
      }
      captureContext.drawImage(video, 0, 0, width, height);
      const blob = await new Promise((resolve) => capture.toBlob(resolve, 'image/jpeg', 0.7));
      if (blob) await infer(blob, capture, token);
    }
  } catch (error) {
    if (token === generation) { stopCamera(false); message('Camera frame could not be read. Please restart the camera.', true); }
  }
  // At most one request in flight, at most four per second, with backoff on errors.
  if (live && token === generation) setTimeout(() => cameraLoop(token), Math.max(retryDelay, 250 - (performance.now() - started), 0));
}
$('start').addEventListener('click', async () => {
  stopCamera(false);
  const token = generation;
  if (!navigator.mediaDevices?.getUserMedia) {
    message('Camera access requires HTTPS or localhost and a supported browser.', true);
    return;
  }
  requestingCamera = true;
  $('start').disabled = true;
  $('state').textContent = 'Opening camera';
  message('Allow camera access in your browser to continue.');
  try {
    const acquired = await navigator.mediaDevices.getUserMedia({video: {width: {ideal: 640}, height: {ideal: 480}, frameRate: {ideal: 30, max: 30}, facingMode: 'environment'}, audio: false});
    if (token !== generation) { acquired.getTracks().forEach((track) => track.stop()); return; }
    stream = acquired;
    video.srcObject = stream;
    video.hidden = false;
    await video.play();
    if (token !== generation) return;
    live = true;
    retryDelay = 0;
    latestDetection = null;
    result.width = video.videoWidth;
    result.height = video.videoHeight;
    result.classList.add('overlay');
    result.hidden = false;
    $('placeholder').hidden = true;
    for (const track of stream.getTracks()) track.addEventListener('ended', () => { if (token === generation) stopCamera(); });
    resetResults();
    $('source-label').textContent = 'Camera';
    $('start').hidden = true;
    $('stop').hidden = false;
    $('state').textContent = 'Processing';
    message('Camera is live. Loading the fast detector for the first frame…');
    cameraLoop(token);
  } catch (error) {
    if (token !== generation) return;
    stopCamera(false);
    const errors = {NotAllowedError: 'Camera permission was denied. Allow camera access in browser settings and try again.', NotFoundError: 'No camera was found. Connect one or choose an image.', NotReadableError: 'The camera is unavailable. Close other camera apps and try again.'};
    message(errors[error.name] || 'Could not start the camera. Try an image instead.', true);
  } finally {
    requestingCamera = false;
    $('start').disabled = false;
  }
});
$('stop').addEventListener('click', () => stopCamera());
$('confidence').addEventListener('input', () => { $('confidence-value').textContent = `${$('confidence').value}%`; });
$('upload').addEventListener('change', async (event) => {
  const file = event.target.files[0];
  event.target.value = '';
  if (!file) return;
  stopCamera(false);
  const token = generation;
  if (file.size > 4_000_000) { message('Choose an image of 4 MB or smaller.', true); return; }
  const url = URL.createObjectURL(file);
  const picture = new Image();
  try {
    picture.src = url;
    await picture.decode();
    if (token !== generation) return;
    if (picture.naturalWidth * picture.naturalHeight > 16000000) throw new Error('Choose an image of 16 megapixels or smaller.');
    resetResults();
    $('source-label').textContent = file.name;
    $('state').textContent = 'Processing';
    message('Looking for objects… The first detection may take a few minutes while the model loads.');
    await infer(file, picture, token);
  } catch (error) {
    if (token === generation) message(error.message || 'This image could not be opened.', true);
  } finally {
    URL.revokeObjectURL(url);
  }
});
window.addEventListener('pagehide', () => stopCamera(false));
document.addEventListener('visibilitychange', () => { if (document.hidden && (live || requestingCamera)) stopCamera(); });
