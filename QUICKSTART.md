# DeepRelief CPU: quick start

## 1. Install, once

Requires Python 3.12 to 3.14.

**1. Get the project**

```bash
git clone https://github.com/bradleycolas/deeprelief-cpu.git
cd deeprelief-cpu
```

Without Git: [download the ZIP file](https://github.com/bradleycolas/deeprelief-cpu/archive/refs/heads/main.zip),
extract it, then open a terminal in the extracted folder.

**2. Run the setup script**

```bash
# macOS
python3 MacConfig.py --with distance
# Windows
py WindowsConfig.py --with distance
```

Distances in meters need a model whose license forbids commercial use:
the script asks first. Leave out `--with distance` for depth maps only.

## 2. Open the interface

```bash
python3 main.py
```

On Windows: `py main.py`. The page opens at http://127.0.0.1:8765.

1. Choose an image, or drop it on the page.
2. Pick what you need: a depth map, a color map, or distances.
3. Press **Process image**.
4. With distances, click two points on the image to measure between
   them. The 3D files can be downloaded on the left.

## 3. Or use the command line

```bash
python3 main.py photo.jpg --distance
```

This writes, next to the image: `photo_depth.png`,
`photo_depthcolor.png`, `photo.ply`, `photo.glb` and
`photo-preview.png`. All options: `python3 main.py --help`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.12 to 3.14 required` | Install one from python.org, then run the script again |
| `Could not reach pypi.org` | Connect to the internet and run it again; finished steps are skipped |
| SSL error on macOS | Run `/Applications/Python 3.x/Install Certificates.command` |
| `DLL load failed` on Windows | Install the [VC++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| `DeepRelief is not installed yet` | Run `MacConfig.py` or `WindowsConfig.py` first |
| `Model not found` | Run the `--install` command shown in the message |
