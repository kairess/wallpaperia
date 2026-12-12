"""잠금화면이 Live Photo 영상의 어느 구간을 재생하는지 확인하는 테스트 라이브포토.

    uv run python -m wallpaperia.livetest            # 3초, 키 사진 1.5초
    uv run python -m wallpaperia.livetest --key 2.0

가운데에 재생 시각(초)이 크게, 아래에 차오르는 막대(흰 세로선 = 키 사진)가 나온다.
잠금화면에서 깨웠을 때 보이는 숫자 범위로 재생 구간을 알 수 있다.
측정 결과 (iPhone 17, 3초·키 1.5초): 화면이 밝아진 뒤 1.2 -> 1.5가 느리게 재생되고 1.5에서 멈춘다.
결과: <WALLPAPERS>/live/livetest_k<키>.pvt
"""

import argparse
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wallpaperia import LIVE_DIR
from wallpaperia.canvas import DEVICES
from wallpaperia.livephoto import MOVIE_FPS, MOVIE_SIZE, encode, package

FONT = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def frame(t: float, duration: float, key: float, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    s = w / 1206
    # 배경: 시간에 따라 색이 도는 세로 그라데이션
    y = np.linspace(0, 1, h)[:, None]
    hue = 2 * np.pi * t / duration
    base = np.stack([0.35 + 0.25 * np.sin(hue + y * 3 + k * 2.1) for k in range(3)], -1)
    img = Image.fromarray((np.broadcast_to(base, (h, w, 3)) * 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    big, small = ImageFont.truetype(FONT, round(360 * s)), ImageFont.truetype(FONT, round(80 * s))
    d.text((w / 2, h * 0.42), f"{t:.2f}", font=big, fill="white", anchor="mm", stroke_width=round(10 * s),
           stroke_fill="black")
    d.text((w / 2, h * 0.56), f"KEY {key:.2f}s", font=small, fill="white", anchor="mm", stroke_width=round(4 * s),
           stroke_fill="black")
    # 진행 막대와 키 위치
    x0, x1, yb, bh = round(80 * s), w - round(80 * s), round(h * 0.68), round(70 * s)
    d.rectangle([x0, yb, x1, yb + bh], outline="white", width=round(6 * s))
    d.rectangle([x0, yb, x0 + (x1 - x0) * t / duration, yb + bh], fill=(255, 200, 0))
    xk = x0 + (x1 - x0) * key / duration
    d.rectangle([xk - round(6 * s), yb - round(40 * s), xk + round(6 * s), yb + bh + round(40 * s)], fill="white")
    # 좌우로 왕복하는 공 (어느 순간이든 움직임이 보이게)
    bx, r = x0 + (x1 - x0) * (0.5 + 0.45 * np.sin(2 * np.pi * t)), round(60 * s)
    d.ellipse([bx - r, h * 0.25 - r, bx + r, h * 0.25 + r], fill="white", outline="black", width=round(6 * s))
    return np.asarray(img)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration", type=float, default=3.0)
    ap.add_argument("--key", type=float, default=1.5, help="키 사진 시점 (초)")
    args = ap.parse_args()
    key_index = round(args.key * MOVIE_FPS)
    name = f"livetest_k{args.key:g}"
    work = LIVE_DIR / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    frames = [frame(i / MOVIE_FPS, args.duration, args.key, MOVIE_SIZE) for i in range(round(args.duration * MOVIE_FPS))]
    encode(frames, MOVIE_FPS, work / "movie.mov")
    Image.fromarray(frame(key_index / MOVIE_FPS, args.duration, args.key, DEVICES["iphone17"])).save(work / "still.png")
    live = package(work / "still.png", work / "movie.mov", LIVE_DIR, name, key_index / MOVIE_FPS)
    print(json.dumps({k: live[k] for k in ("pvt", "ids_match", "still_time")}))


if __name__ == "__main__":
    main()
