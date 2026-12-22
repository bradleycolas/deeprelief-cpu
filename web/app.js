/* DeepRelief interface. three.js is vendored: the page contacts no other host. */

import * as THREE from 'three';

const $ = (id) => document.getElementById(id);
const form = $('form');
const photo = $('photo');
const picture = $('picture');
const image = $('image');
const ruler = $('ruler');
const canvas = $('scene');

let status = null;
let result = null;
let sourceUrl = null;
let current = null;
let points = [];

/* ---------- 3D view ---------- */

let renderer = null;
let cloud = null;
const scene3d = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 1, 0.01, 200);
const orbit = { theta: 0, phi: Math.PI / 2, radius: 1 };
scene3d.background = new THREE.Color(0x181818);

function draw3d() {
  if (current !== '3d' || !renderer) return;
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  renderer.setPixelRatio(window.devicePixelRatio);
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  // Keep the whole photo in view whatever the shape of the window.
  const photoTan = Math.tan(THREE.MathUtils.degToRad(result.fov_y / 2));
  const photoAspect = result.width / result.height;
  const tan = photoTan * Math.max(1, photoAspect / camera.aspect);
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(tan));
  camera.updateProjectionMatrix();
  camera.position.setFromSphericalCoords(orbit.radius, orbit.phi, orbit.theta);
  camera.lookAt(0, 0, 0);
  renderer.render(scene3d, camera);
}

async function load3d() {
  const response = await fetch('/api/geometry');
  if (!response.ok) throw new Error('3D view unavailable');
  const buffer = await response.arrayBuffer();
  if (cloud) {
    scene3d.remove(cloud);
    cloud.geometry.dispose();
    cloud.material.dispose();
  }
  const count = result.points;
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(buffer, 0, count * 3), 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(buffer, count * 12), 3, true));
  // The colors come from an sRGB photo and must be shown unchanged.
  THREE.ColorManagement.enabled = false;
  renderer ??= new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
  const spacing = 2 * Math.tan(THREE.MathUtils.degToRad(result.fov_y / 2)) / result.height;
  const material = new THREE.PointsMaterial({ size: spacing * 1.6, vertexColors: true });
  cloud = new THREE.Points(geometry, material);
  scene3d.add(cloud);
  Object.assign(orbit, { theta: 0.25, phi: Math.PI / 2 - 0.12, radius: 1.1 });
}

let drag = null;
canvas.addEventListener('pointerdown', (e) => {
  drag = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointerup', () => { drag = null; });
canvas.addEventListener('pointercancel', () => { drag = null; });
canvas.addEventListener('pointermove', (e) => {
  if (!drag) return;
  orbit.theta -= (e.clientX - drag[0]) * 0.005;
  orbit.phi = Math.min(3.09, Math.max(0.05, orbit.phi - (e.clientY - drag[1]) * 0.005));
  drag = [e.clientX, e.clientY];
  draw3d();
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  orbit.radius = Math.min(8, Math.max(0.1, orbit.radius * Math.exp(e.deltaY * 0.001)));
  draw3d();
}, { passive: false });

/* ---------- Tabs ---------- */

const VIEWS = {
  image: ['Image', () => sourceUrl],
  depth: ['Depth map', () => result.files.depth],
  color: ['Color heat map', () => result.files.color],
  '3d': ['3D', () => null],
  effect: ['Effect', () => result.files.effect],
};
const canMeasure = (view) => result?.meters && (view === 'image' || view === 'color');

function buildTabs() {
  $('tabs').replaceChildren(...Object.entries(VIEWS)
    .filter(([name, [, url]]) => name === '3d' || url())
    .map(([name, [label]]) => {
      const tab = document.createElement('button');
      tab.type = 'button';
      tab.role = 'tab';
      tab.dataset.view = name;
      tab.textContent = label;
      tab.addEventListener('click', () => show(name));
      return tab;
    }));
  $('tabs').hidden = false;
}

function show(name) {
  current = name;
  for (const tab of $('tabs').children) tab.setAttribute('aria-selected', tab.dataset.view === name);
  $('empty').hidden = true;
  canvas.hidden = name !== '3d';
  picture.hidden = name === '3d';
  picture.classList.toggle('measure', Boolean(canMeasure(name)));
  if (name === '3d') {
    draw3d();
  } else {
    image.src = VIEWS[name][1]();
    image.alt = VIEWS[name][0];
  }
  updateHint();
  layout();
}

/* The color map carries its legend below the photo: only the photo is measurable. */
function photoHeightRatio() {
  if (current !== 'color' || !image.naturalHeight) return 1;
  return (result.height / result.width) / (image.naturalHeight / image.naturalWidth);
}

function layout() {
  if (current === '3d') { draw3d(); return; }
  if (!image.naturalWidth) return;
  const stage = $('stage');
  const scale = Math.min((stage.clientWidth - 32) / image.naturalWidth, (stage.clientHeight - 32) / image.naturalHeight);
  image.style.width = `${image.naturalWidth * scale}px`;
  image.style.height = `${image.naturalHeight * scale}px`;
  drawRuler();
}
image.addEventListener('load', layout);
window.addEventListener('resize', layout);

/* ---------- Ruler ---------- */

function drawRuler() {
  const width = image.clientWidth;
  const height = image.clientHeight * photoHeightRatio();
  ruler.setAttribute('viewBox', `0 0 ${width} ${height}`);
  ruler.style.width = `${width}px`;
  ruler.style.height = `${height}px`;
  if (!canMeasure(current)) { ruler.replaceChildren(); return; }
  const add = (tag, attributes) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  const at = points.map(([u, v]) => [u * width, v * height]);
  const nodes = [];
  if (at.length === 2) {
    const line = { x1: at[0][0], y1: at[0][1], x2: at[1][0], y2: at[1][1] };
    nodes.push(add('line', { ...line, stroke: '#fff', 'stroke-width': 5 }));
    nodes.push(add('line', { ...line, stroke: '#111', 'stroke-width': 2 }));
  }
  for (const [cx, cy] of at) nodes.push(add('circle', { cx, cy, r: 6, fill: '#111', stroke: '#fff', 'stroke-width': 2 }));
  ruler.replaceChildren(...nodes);
}

function updateHint(text) {
  if (text) $('hint').textContent = text;
  else if (current === '3d') $('hint').textContent = result.meters ? 'Drag to rotate, scroll to zoom.' : 'Drag to rotate, scroll to zoom. Proportions are approximate without distances.';
  else if (canMeasure(current)) $('hint').textContent = 'Click two points to measure between them.';
  else $('hint').textContent = '';
}

const meters = (value) => `${value < 10 ? value.toFixed(2) : value.toFixed(1)} m`;

picture.addEventListener('click', async (e) => {
  if (!canMeasure(current)) return;
  const box = image.getBoundingClientRect();
  const u = (e.clientX - box.left) / box.width;
  const v = (e.clientY - box.top) / (box.height * photoHeightRatio());
  if (u < 0 || u > 1 || v < 0 || v > 1) return;
  if (points.length === 2) points = [];
  points.push([u, v]);
  drawRuler();
  if (points.length < 2) { updateHint('Now click the second point.'); return; }
  try {
    const m = await post('/api/measure', { a: points[0], b: points[1] });
    updateHint(`About ${meters(m.distance_m)} between the points. From the camera: ${meters(m.camera_to_a_m)} and ${meters(m.camera_to_b_m)}. Estimates, not a tape measure.`);
  } catch (error) {
    points = [];
    drawRuler();
    updateHint(error.message);
  }
});

/* ---------- Requests ---------- */

async function read(response) {
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error);
  return payload;
}
const post = async (url, body) => read(await fetch(url, { method: 'POST', body: JSON.stringify(body) }));

function setStatus(text, isError = false) {
  $('status').textContent = text;
  $('status').classList.toggle('error', isError);
}

function setBusy(busy) {
  for (const button of document.querySelectorAll('#run, #effects button')) button.disabled = busy;
}

/* What the current choices need, and the license terms that come with them. */
function updateNotice() {
  if (!status) return true;
  const bundles = [$('model').value];
  if (form.output.value === 'distance') bundles.push('distance');
  if ($('quality').checked) bundles.push('quality');
  const installed = (name) => status.bundles[name] ?? status.models.find((m) => m.key === name).installed;
  const missing = bundles.filter((name) => !installed(name));
  const used = [$('model').value, ...(bundles.includes('distance') ? ['moge'] : [])];
  const restricted = status.models.filter((m) => used.includes(m.key) && !m.commercial_use);
  const lines = [];
  if (missing.length) lines.push(`Not installed. Run: python main.py --install ${missing.join(' ')}`);
  if (restricted.length) lines.push(`${restricted.map((m) => `${m.title} (${m.license})`).join(', ')}: non-commercial use only.`);
  $('notice').textContent = lines.join(' ');
  $('run').disabled = missing.length > 0;
  return missing.length === 0;
}
form.addEventListener('change', updateNotice);

function setFile() {
  $('file-name').textContent = photo.files[0]?.name ?? 'Choose an image, or drop it here';
}
photo.addEventListener('change', setFile);
for (const type of ['dragover', 'dragleave', 'drop']) {
  $('drop').addEventListener(type, (e) => {
    e.preventDefault();
    $('drop').classList.toggle('over', type === 'dragover');
    if (type === 'drop' && e.dataTransfer.files.length) {
      photo.files = e.dataTransfer.files;
      setFile();
    }
  });
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = photo.files[0];
  if (!file) return;
  const body = new FormData();
  body.append('photo', file);
  body.append('output', form.output.value);
  body.append('model', $('model').value);
  body.append('power', $('power').value);
  if ($('quality').checked) body.append('quality', '1');
  setBusy(true);
  setStatus('Processing on this computer...');
  $('focal').hidden = true;
  try {
    result = await read(await fetch('/api/process', { method: 'POST', body }));
    // Result files keep the same name from one image to the next.
    for (const key of ['depth', 'color']) if (result.files[key]) result.files[key] += `?${Date.now()}`;
    points = [];
    if (sourceUrl) URL.revokeObjectURL(sourceUrl);
    sourceUrl = URL.createObjectURL(file);
    await load3d();
    setStatus(`Done in ${result.seconds} s.`);
    $('focal').hidden = !result.meters || result.focal_known;
    const links = [['depth', 'Depth map'], ['color', 'Color map'], ['ply', '.ply'], ['glb', '.glb']];
    $('downloads').replaceChildren('Download: ', ...links.filter(([key]) => result.files[key]).flatMap(([key, label], i) => {
      const link = document.createElement('a');
      link.href = result.files[key];
      link.download = '';
      link.textContent = label;
      return i ? [', ', link] : [link];
    }));
    $('results').hidden = false;
    buildTabs();
    show(result.files.color ? 'color' : 'depth');
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setBusy(false);
    updateNotice();
  }
});

$('effects').addEventListener('click', async (e) => {
  const effect = e.target.dataset.effect;
  if (!effect) return;
  setBusy(true);
  setStatus('Applying the effect...');
  try {
    const { file } = await post('/api/effect', { effect });
    result.files.effect = `${file}?${Date.now()}`;
    buildTabs();
    show('effect');
    setStatus('');
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    setBusy(false);
    updateNotice();
  }
});

try {
  status = await read(await fetch('/api/status'));
  updateNotice();
} catch {
  setStatus('The local server is not responding.', true);
}
