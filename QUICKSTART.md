# DeepRelief CPU — QUICKSTART

Five minutes from zero to your first 3D photo. Everything stays on your machine.

## 1. Install (once)

```bash
# macOS
python3 MacConfig.py

# Windows
py WindowsConfig.py
```

This creates `.venv`, installs the pinned dependencies, downloads and verifies
the official model weights (SHA-256), and exports the ONNX model. It takes a few
minutes the first time; re-running skips what is already done.

Requires Python 3.10+. No internet after install.

## 2. Open the web UI

```bash
python main.py
```

Your browser opens at http://127.0.0.1:8765. Drop in a photo, drag to rotate,
scroll to zoom, download the `.ply` / `.glb`.

## 3. Or use the command line

```bash
python main.py photo.jpg
# writes: photo.ply, photo.glb, photo-preview.png
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.10+ required` | Install from python.org, re-run the config |
| `No internet connection` | Connect, re-run; the script resumes where it stopped |
| SSL error on macOS | Run `/Applications/Python 3.x/Install Certificates.command` |
| `DLL load failed` on Windows | Install the [VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| `DeepRelief is not installed yet` | Run `MacConfig.py` / `WindowsConfig.py` first |
