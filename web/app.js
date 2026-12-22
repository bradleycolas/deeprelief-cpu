/* DeepRelief viewer: upload a photo, get a rotatable point cloud.
   three.js is vendored (web/vendor/), so the page phones home to nobody. */

import * as THREE from 'three';

const healthEl = document.getElementById('health');
const statusEl = document.getElementById('status');
const downloadsEl = document.getElementById('downloads');
const canvas = document.getElementById('scene');

const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111111);
const camera = new THREE.PerspectiveCamera(50, 2, 0.01, 100);
camera.position.set(0, 0, 2.2);

let points = null;
let dragging = false, px = 0, py = 0, theta = 0.6, phi = 1.1, radius = 2.2;

function fitCanvas() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener('resize', fitCanvas);

function updateCamera() {
  camera.position.set(
    radius * Math.sin(phi) * Math.sin(theta),
    radius * Math.cos(phi),
    radius * Math.sin(phi) * Math.cos(theta),
  );
  camera.lookAt(0, 0, 0);
}
canvas.addEventListener('pointerdown', (e) => { dragging = true; px = e.clientX; py = e.clientY; });
window.addEventListener('pointerup', () => { dragging = false; });
window.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  theta -= (e.clientX - px) * 0.005;
  phi = Math.min(Math.PI - 0.05, Math.max(0.05, phi - (e.clientY - py) * 0.005));
  px = e.clientX; py = e.clientY;
  updateCamera();
});
canvas.addEventListener('wheel', (e) => {
  e.preventDefault();
  radius = Math.min(8, Math.max(0.5, radius * (1 + Math.sign(e.deltaY) * 0.1)));
  updateCamera();
}, { passive: false });

function renderLoop() {
  requestAnimationFrame(renderLoop);
  renderer.render(scene, camera);
}

async function checkHealth() {
  try {
    const r = await fetch('/api/health');
    const j = await r.json();
    healthEl.textContent = j.model ? 'model ready.' : 'model missing: run MacConfig.py / WindowsConfig.py.';
  } catch {
    healthEl.textContent = 'server unreachable.';
  }
}

document.getElementById('upload-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const file = document.getElementById('photo').files[0];
  if (!file) return;
  lastFile = file;
  statusEl.textContent = 'Processing locally...';
  downloadsEl.innerHTML = '';
  document.getElementById('effects').hidden = true;
  const form = new FormData();
  form.append('photo', file);
  if (document.getElementById('quality').checked) form.append('quality', '1');
  try {
    const r = await fetch('/api/process', { method: 'POST', body: form });
    if (!r.ok) throw new Error(await r.text());
    const j = await r.json();
    statusEl.textContent = `${j.points} points in ${j.seconds.toFixed(1)}s.`;
    downloadsEl.innerHTML =
      `<a href="${j.ply}" download>Download .ply</a> · <a href="${j.glb}" download>Download .glb</a>`;

    const g = await (await fetch(j.geometry)).json();
    const positions = new Float32Array(g.positions);
    const colors = new Float32Array(g.colors);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    const mat = new THREE.PointsMaterial({ size: 0.004, vertexColors: true });
    if (points) { scene.remove(points); points.geometry.dispose(); }
    points = new THREE.Points(geo, mat);
    scene.add(points);
    fitCanvas();
    document.getElementById('effects').hidden = false;
  } catch (err) {
    statusEl.textContent = `Error: ${err.message}`;
  }
});

let lastFile = null;
const effectStatus = document.getElementById('effect-status');
const effectResult = document.getElementById('effect-result');
document.querySelectorAll('#effects button').forEach((btn) => {
  btn.addEventListener('click', async () => {
    if (!lastFile) return;
    effectStatus.textContent = 'Applying effect locally...';
    const form = new FormData();
    form.append('photo', lastFile);
    form.append('effect', btn.dataset.effect);
    try {
      const r = await fetch('/api/effect', { method: 'POST', body: form });
      if (!r.ok) throw new Error(await r.text());
      const blob = await r.blob();
      effectResult.src = URL.createObjectURL(blob);
      effectStatus.textContent = '';
    } catch (err) {
      effectStatus.textContent = `Error: ${err.message}`;
    }
  });
});

fitCanvas();
updateCamera();
renderLoop();
checkHealth();
