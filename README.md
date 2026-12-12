# wallpaperia

[한국어](README.ko.md)

Turn any image into an iPhone wallpaper, locally on Apple Silicon:

1. **Outpaint** it to the iPhone 17 size (1206×2622).
2. Optionally **edit** one region.
3. Turn it into a **Live Photo** that moves on the Lock Screen.

<p align="center">
  <img src="docs/live_1.gif" width="240">
  <img src="docs/live_2.gif" width="240">
  <img src="docs/live_3.gif" width="240">
</p>
<p align="center"><sub>Lock Screen playback, approximated: the 0.5 s before the key photo at 3× slower, then the still.</sub></p>

## Setup

```bash
uv sync
uv run python -m wallpaperia.download          # or: flux2-lora flux3 qwen21 ltx
```

- Weights go to the Hugging Face cache. Set `HF_HOME` to put them on another drive.
- Images live under `WALLPAPERS` (default `~/Pictures/Wallpapers`): `src/` for inputs, then `out/` and `live/` for results.
- Requires `ffmpeg` and Xcode command-line tools. The Swift tools compile on first use.

## Outpaint

```bash
uv run python -m wallpaperia.outpaint                      # every image in src/, every model
uv run python -m wallpaperia.outpaint -m flux3 -i 3.jpeg
```

- **Models:** `flux2-lora` (FLUX.2 klein 4B + fal outpaint LoRA), `flux3` (FLUX 3 Image Klein) and `qwen21` (Qwen-Image 2.1).
- **How it works:** the input is the image on a green canvas. The model fills the green areas, then the original pixels are composited back. SIFT alignment fixes the model shifting or rescaling the image, and a LAB match fixes color drift.
- **Output:** `out/<model>/<name>.png`. A side-by-side comparison goes to `out/compare/`.

![](docs/outpaint_1.png)
![](docs/outpaint_2.png)
![](docs/outpaint_3.png)

## Edit a region

```bash
uv run python -m wallpaperia.edit /path/to/wallpaper.png "Replace her shorts with long black leather pants" --box 560 1550 960 2140
```

Only the box changes. The model output is aligned and color-matched to the input.

<img src="docs/edit_2.png" width="480">

## Live Photo wallpaper

```bash
uv run python -m wallpaperia.alive /path/to/photo.jpg      # or: qwen21/3 (= out/qwen21/3.png)
```

Takes about 6 minutes per photo. Steps:

1. A local VLM (Qwen3-VL-4B) writes a prompt: small natural motion, frozen people, locked camera.
2. LTX-2.5 distilled renders 4 candidates of 2.4 s each. The first frame is the photo, and a weak guide is placed just *after* the clip so the motion drifts back toward it.
3. Candidates are scored on camera shake, face distortion, color drift, new objects and amount of motion (`qa.py`), and the best one is kept.
4. The result is stabilized, color-matched and re-timed for the Lock Screen (below).
5. It is packaged as `live/<name>_alive.pvt`. Send **that one file** with AirDrop, set it as the wallpaper, and turn on the Live Photo button.

`_preview.mp4` shows the whole movie. `_lock_preview.mp4` approximates the Lock Screen.

### What the Lock Screen needs (found by testing on a device)

- **Which part plays.** On wake, the Lock Screen plays only the ~0.3–0.5 s before the key photo, in slow motion, and stops on it. `livetest.py` makes a timer Live Photo that shows this. So the 3 s movie is laid out as:
  - 0–0.9 s: motion
  - 0.9–1.5 s: the same motion played backwards and fast, landing exactly on the photo
  - 1.5 s: the key photo
  - after 1.5 s: the photo, held still

  The Photos app plays the whole movie at normal speed, so there it looks fast.
- **Brightness.** Apple displays Rec.709 video with gamma ≈1.96, so video looks brighter than the sRGB photo and the brightness jumps on the switch. `livephoto.encode` pre-compensates for this.
- **AirDrop.** A HEIC and a MOV sent separately arrive as a photo and a video. The `.pvt` bundle (HEIC + MOV + `metadata.plist`) arrives as one Live Photo.
- **File format** (`tools/livephoto.swift`, layout from LivePaper, MIT):
  - HEVC 8-bit at 30 fps, long side ≤1920.
  - A matching content identifier in the HEIC and the MOV.
  - A `live-photo-info` sample on every frame, and still-image-time at least 0.5 s in.

## Code

| File | Purpose |
|---|---|
| `outpaint.py`, `backends.py`, `canvas.py` | Outpainting: model wrappers, layout, alignment, compositing |
| `edit.py` | Region edit |
| `alive.py` | Photo → Live Photo pipeline |
| `motionprompt.py` | VLM motion prompt |
| `qa.py` | Candidate metrics and stabilization |
| `livephoto.py` | Encoding, HEIC/MOV packaging, `.pvt` bundle (CLI: bundle existing pairs) |
| `livetest.py` | Lock Screen playback test |
| `download.py` | Model downloads |
| `tools/*.swift` | `livephoto` (HEIC+MOV writer), `checklive` (validator), `faces` (Vision face boxes) |
