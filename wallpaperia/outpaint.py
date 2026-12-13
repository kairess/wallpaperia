"""원본 이미지들을 아이폰 배경화면 크기로 아웃페인팅하고 모델별 결과를 비교한다.

    uv run python -m wallpaperia.outpaint                          # 세 모델 전부, 기본 설정
    uv run python -m wallpaperia.outpaint -m flux2-lora -i 1.webp  # 모델/이미지 일부만
    uv run python -m wallpaperia.outpaint --mp 2.0 --zoom 1.3      # 더 큰 생성 해상도, 원본 확대

결과: <out>/<모델>/<이름>.png (최종), <이름>_raw.png (재합성 전), <이름>_input.png (모델 입력),
      <out>/compare/<이름>.jpg (입력과 모델별 결과를 나란히 놓은 비교 시트), <out>/runs.jsonl (실행 기록)
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from wallpaperia import OUT_DIR, SRC_DIR
from wallpaperia.backends import BACKENDS, DEVICE
from wallpaperia.canvas import DEVICES, composite, gen_size, make_layout, place

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".avif"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-m", "--models", nargs="+", choices=list(BACKENDS), default=list(BACKENDS))
    p.add_argument("-i", "--images", nargs="+", help="src 안의 파일 이름 (기본: 전부)")
    p.add_argument("--src", type=Path, default=SRC_DIR)
    p.add_argument("--out", type=Path, default=OUT_DIR)
    p.add_argument("--device", choices=list(DEVICES), default="iphone17", help="배경화면 해상도 프리셋")
    p.add_argument("--mp", type=float, default=1.0, help="생성 해상도(메가픽셀). 모델 상한을 넘으면 상한으로 맞춘다")
    p.add_argument("--zoom", type=float, default=1.0, help="1=원본 전체가 보이게, >1이면 확대(좌우가 잘림)")
    p.add_argument("--anchor", type=float, default=0.5, help="원본 세로 위치 0(위)~1(아래)")
    p.add_argument("--steps", type=int, help="샘플링 스텝 (기본: 모델별 권장값)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--prompt", default="", help="장면 설명 추가 (예: 'a sunny rooftop in a city')")
    p.add_argument("--feather", type=int, default=24, help="원본 재합성 경계 블렌딩 폭(px, 최종 해상도 기준)")
    p.add_argument("--no-align", action="store_true", help="모델이 그린 위치 대신 계획한 위치에 원본을 붙인다")
    p.add_argument("--no-color-match", action="store_true", help="생성 영역 색을 원본에 맞추지 않는다")
    p.add_argument("--recomposite", action="store_true", help="생성은 건너뛰고 저장된 _raw.png로 재합성만 다시 한다")
    return p.parse_args()


def list_images(src: Path, names: list[str] | None) -> list[Path]:
    if names:
        return [src / n for n in names]
    return sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def label(img: Image.Image, text: str) -> Image.Image:
    img = img.copy()
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=max(24, img.width // 22))
    l, t, r, b = draw.textbbox((0, 0), text, font=font)
    draw.rectangle((0, 0, r - l + 24, b - t + 20), fill=(0, 0, 0))
    draw.text((12, 8), text, fill=(255, 255, 255), font=font)
    return img


def compare_sheet(out: Path, stem: str, models: list[str], thumb_w: int = 603) -> Path | None:
    tiles = []
    first_input = next((out / m / f"{stem}_input.png" for m in models if (out / m / f"{stem}_input.png").exists()), None)
    if first_input:
        tiles.append(("input", Image.open(first_input)))
    for m in models:
        f = out / m / f"{stem}.png"
        if f.exists():
            tiles.append((m, Image.open(f)))
    if len(tiles) < 2:
        return None
    thumbs = []
    for name, im in tiles:
        th = round(im.height * thumb_w / im.width)
        thumbs.append(label(im.convert("RGB").resize((thumb_w, th), Image.LANCZOS), name))
    h = max(t.height for t in thumbs)
    sheet = Image.new("RGB", (thumb_w * len(thumbs) + 8 * (len(thumbs) - 1), h), (20, 20, 20))
    for i, t in enumerate(thumbs):
        sheet.paste(t, (i * (thumb_w + 8), 0))
    path = out / "compare" / f"{stem}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)
    return path


def main():
    args = parse_args()
    width, height = DEVICES[args.device]
    images = list_images(args.src, args.images)
    print(f"device={DEVICE} target={width}x{height} images={[p.name for p in images]} models={args.models}", flush=True)

    for model_name in args.models:
        backend = BACKENDS[model_name]()
        mp = min(args.mp, backend.max_mp) if backend.max_mp else args.mp
        gw, gh = gen_size(width, height, mp, backend.multiple)
        out_dir = args.out / model_name
        out_dir.mkdir(parents=True, exist_ok=True)

        load_s = 0.0
        if not args.recomposite:
            t0 = time.time()
            backend.load()
            load_s = time.time() - t0
            print(f"[{model_name}] 로드 {load_s:.0f}s, 생성 해상도 {gw}x{gh}", flush=True)

        for path in images:
            src = Image.open(path).convert("RGB")
            layout = make_layout(src, width, height, args.zoom, args.anchor)
            raw_path = out_dir / f"{path.stem}_raw.png"

            if args.recomposite:
                if not raw_path.exists():
                    print(f"[{model_name}] {path.name}: _raw.png 없음, 건너뜀", flush=True)
                    continue
                raw, info, gen_s = Image.open(raw_path).convert("RGB"), {}, 0.0
            else:
                canvas = place(src, layout, (gw, gh))
                canvas.save(out_dir / f"{path.stem}_input.png")
                t1 = time.time()
                raw, info = backend.generate(canvas, args.prompt, args.seed, args.steps)
                gen_s = time.time() - t1
                raw.resize((width, height), Image.LANCZOS).save(raw_path)
                if "upsampled_prompt" in info:
                    (out_dir / f"{path.stem}_prompt.txt").write_text(info["upsampled_prompt"] or "")

            final, align_info = composite(raw, src, layout, args.feather, align=not args.no_align,
                                          color_match=not args.no_color_match)
            final.save(out_dir / f"{path.stem}.png")

            record = {
                "model": model_name, "image": path.name, "src_size": src.size, "target": [width, height],
                "gen_size": [gw, gh], "generated_area": round(layout.filled_ratio(), 3), "seed": args.seed,
                "steps": args.steps, "zoom": args.zoom, "seconds": round(gen_s, 1), "load_seconds": round(load_s, 1),
                "recomposite": args.recomposite, **align_info,
                **{k: v for k, v in info.items() if k != "upsampled_prompt"},
            }
            with open(args.out / "runs.jsonl", "a") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"[{model_name}] {path.name}: {gen_s:.0f}s (생성 영역 {layout.filled_ratio():.0%}) "
                  f"정렬 {align_info.get('align')}/{align_info.get('placement')} scale={align_info.get('align_scale')} "
                  f"shift={align_info.get('align_shift_px')}", flush=True)

        if not args.recomposite:
            backend.unload()

    for path in images:
        sheet = compare_sheet(args.out, path.stem, list(BACKENDS))
        if sheet:
            print(f"비교 시트: {sheet}", flush=True)


if __name__ == "__main__":
    main()
