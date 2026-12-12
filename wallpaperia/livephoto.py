"""영상 인코딩과 iPhone Live Photo 패키징 (HEIC + MOV + AirDrop용 .pvt 묶음).

    uv run python -m wallpaperia.livephoto /path/to/<이름>.HEIC ...   # 이미 있는 쌍을 .pvt로 묶기

- encode(): 프레임 -> 30fps 884x1920 영상. Apple 기기에서 원본 sRGB 사진과 같은 밝기로 보이게 톤을 맞춘다.
- package(): tools/livephoto(HEIC + 잠금화면용 메타데이터가 든 MOV) -> tools/checklive 검사 -> .pvt 묶음.
"""

import argparse
import json
import os
import plistlib
import shutil
import subprocess
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wallpaperia import ROOT

MOVIE_SIZE = (884, 1920)  # iPhone 17 비율, 잠금화면 상한(긴 변 1920)
MOVIE_FPS = 30

# Apple(macOS·iOS)은 Rec.709로 표시된 영상을 감마 약 1.96으로 풀어 보여준다 (sRGB 사진은 약 2.2).
# 그대로 넣으면 영상이 사진보다 중간톤에서 8~11 밝아져, 잠금화면에서 영상 -> 사진으로 넘어갈 때 밝기가 튄다.
# sRGB로 본 밝기와 같아지도록 값을 미리 바꿔 넣는다 (Mac 색관리로 잰 차이: 수정 전 +10, 수정 후 ±1 이내).
APPLE_709_GAMMA = 1.961
_x = np.arange(256, dtype=np.float64) / 255
_linear = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4)
APPLE_VIDEO_LUT = np.round(_linear ** (1 / APPLE_709_GAMMA) * 65535).astype("<u2")

# HEIC와 MOV를 따로 AirDrop하면 iPhone은 사진과 영상 두 개로 받는다. macOS가 Live Photo 묶음
# (com.apple.private.live-photo-bundle)으로 인식하는 <이름>.pvt 폴더에 둘과 이 plist를 넣어 보내면 한 장으로 들어간다.
PVT_METADATA = {"PFVideoComplementMetadataVersionKey": "1"}


def tool(name: str) -> Path:
    """tools/<name>.swift를 필요하면 컴파일해서 실행 파일 경로를 돌려준다."""
    src, exe = ROOT / "tools" / f"{name}.swift", ROOT / "tools" / "bin" / name
    if not exe.exists() or exe.stat().st_mtime < src.stat().st_mtime:
        exe.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", "-swift-version", "5", str(src), "-o", str(exe)], check=True,
                       stderr=subprocess.DEVNULL)
    return exe


def run_tool(name: str, *args: str) -> dict:
    """JSON을 출력하는 Swift 도구를 실행한다."""
    out = subprocess.run([str(tool(name)), *map(str, args)], check=True, capture_output=True, text=True).stdout
    return json.loads(out)


def encode(frames: list[np.ndarray], fps: float, path: Path, codec: str = "prores", size=MOVIE_SIZE) -> None:
    """RGB 프레임(fps) -> MOVIE_FPS, size로 저장. codec: prores(Live Photo 입력) / h264(미리보기).
    Rec.709로 표시하고 Apple 감마에 맞춰 톤을 미리 바꾼다."""
    h, w = frames[0].shape[:2]
    vcodec = (["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"] if codec == "prores"
              else ["-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-",
                          "-vf", f"framerate=fps={MOVIE_FPS},scale={size[0]}:{size[1]}:flags=lanczos"
                                 ":out_color_matrix=bt709:out_range=tv",
                          *vcodec, *tags, str(path)], stdin=subprocess.PIPE)
    for f in frames:
        p.stdin.write(np.ascontiguousarray(APPLE_VIDEO_LUT[f]).tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")


def make_bundle(heic: Path, mov: Path) -> Path:
    """heic 옆에 <이름>.pvt를 (다시) 만든다. 안의 파일은 하드링크라 용량을 더 쓰지 않는다."""
    bundle = heic.with_suffix(".pvt")
    partial = heic.parent / f".{heic.stem}-{uuid.uuid4()}"
    partial.mkdir()
    try:
        for src in (heic, mov):
            try:
                os.link(src, partial / src.name)
            except OSError:
                shutil.copy2(src, partial / src.name)
        (partial / "metadata.plist").write_bytes(plistlib.dumps(PVT_METADATA, fmt=plistlib.FMT_XML))
        if bundle.exists():
            shutil.rmtree(bundle)
        partial.rename(bundle)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    return bundle


def package(still: Path, movie: Path, out_dir: Path, name: str, key_seconds: float) -> dict:
    """still(배경화면 해상도 PNG) + movie(ProRes) -> <out_dir>/<name>.HEIC, .MOV, .pvt 와 검사 결과.
    key_seconds: 키 사진(정지 사진) 시점. 그 프레임은 still과 같아야 한다."""
    made = run_tool("livephoto", still, movie, out_dir, name, key_seconds)
    check = run_tool("checklive", made["heic"], made["mov"])
    bundle = make_bundle(Path(made["heic"]), Path(made["mov"]))
    still_time = [t["still_time"] for t in check["metadata_tracks"] if "still_time" in t]
    return {**made, "pvt": str(bundle), "ids_match": check["ids_match"], "still_time": still_time}


def contact_sheet(frames: list[np.ndarray], still: np.ndarray, fps: float, path: Path) -> None:
    """시간별 프레임 5장 + 움직임 지도(원본과의 최대 차이, 밝을수록 많이 움직임)."""
    idx = np.linspace(0, len(frames) - 1, 5).round().astype(int)
    tiles = [Image.fromarray(frames[i]) for i in idx]
    diff = np.max([np.abs(f.astype(np.int16) - still.astype(np.int16)).mean(-1) for f in frames], axis=0)
    heat = cv2.applyColorMap(np.clip(diff * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    tiles.append(Image.fromarray(cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)))
    labels = [f"{i / fps:.2f}s" for i in idx] + ["motion"]
    tw = 300
    th = round(tiles[0].height * tw / tiles[0].width)
    sheet = Image.new("RGB", (tw * len(tiles) + 6 * (len(tiles) - 1), th), (20, 20, 20))
    font = ImageFont.load_default(size=22)
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        t = t.resize((tw, th), Image.LANCZOS)
        ImageDraw.Draw(t).text((8, 6), lab, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        sheet.paste(t, (k * (tw + 6), 0))
    sheet.save(path, quality=88)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("heic", nargs="+", type=Path, help="Live Photo HEIC (같은 이름의 .MOV가 옆에 있어야 함)")
    for heic in ap.parse_args().heic:
        mov = heic.with_suffix(".MOV")
        if not mov.exists():
            raise SystemExit(f"{mov} 없음")
        print(make_bundle(heic, mov))


if __name__ == "__main__":
    main()
