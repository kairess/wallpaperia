"""완성된 배경화면의 일부만 편집 모델로 고친다. 지정한 영역만 바꾸고 나머지 픽셀은 그대로 둔다.

    uv run python -m wallpaperia.edit /path/to/2.png "Replace her shorts with long leather pants" \\
        --box 560 1550 960 2140

결과: <이름>_edit.png (영역만 반영한 최종), <이름>_edit_raw.png (모델 출력 전체), <이름>_edit_prompt.txt
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from wallpaperia.backends import BACKENDS
from wallpaperia.canvas import match_colors, sift_similarity


def box_mask(width: int, height: int, box: tuple[int, int, int, int], feather: int) -> np.ndarray:
    """box 안=1, 바깥=0. 경계는 box 안쪽으로 feather 픽셀 블렌딩 (이미지 가장자리에 닿은 변은 그대로)."""
    l, t, r, b = box
    hard = np.zeros((height, width), np.uint8)
    hard[t:b, l:r] = 255
    if feather <= 0:
        return hard.astype(np.float32) / 255
    p = feather + 2
    padded = cv2.copyMakeBorder(hard, p, p, p, p, cv2.BORDER_REPLICATE)
    eroded = cv2.erode(padded, np.ones((2 * feather + 1, 2 * feather + 1), np.uint8))
    soft = cv2.GaussianBlur(eroded, (0, 0), feather / 2)[p:-p, p:-p]
    return np.minimum(soft, hard).astype(np.float32) / 255


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path)
    p.add_argument("prompt")
    p.add_argument("--box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                   help="바꿀 영역 (픽셀). 없으면 이미지 전체를 모델 출력으로 바꾼다")
    p.add_argument("-m", "--model", choices=["flux3", "qwen21"], default="flux3")
    p.add_argument("--seed", type=int, nargs="+", default=[42], help="여러 개면 시드마다 결과를 따로 저장")
    p.add_argument("--steps", type=int)
    p.add_argument("--feather", type=int, default=24)
    p.add_argument("--out", type=Path, help="기본: <이름>_edit.png (시드가 여럿이면 _s<시드>가 붙는다)")
    args = p.parse_args()

    src = Image.open(args.image).convert("RGB")
    out = args.out or args.image.with_name(f"{args.image.stem}_edit.png")

    backend = BACKENDS[args.model]()
    backend.load()
    for seed in args.seed:
        path = out.with_name(f"{out.stem}_s{seed}{out.suffix}") if len(args.seed) > 1 else out
        raw, info = backend.edit(src, args.prompt, seed, args.steps)
        raw.save(path.with_name(f"{path.stem}_raw.png"))
        if info.get("upsampled_prompt"):
            path.with_name(f"{path.stem}_prompt.txt").write_text(info["upsampled_prompt"])
        result = merge(src, raw, args.box, args.feather)
        result.pop("image").save(path)
        print(json.dumps({"out": str(path), "seed": seed, "box": args.box, **result}, ensure_ascii=False), flush=True)
    backend.unload()


def merge(src: Image.Image, raw: Image.Image, box, feather: int) -> dict:
    """모델 출력을 입력 좌표에 맞춘 뒤 box 영역만 입력 위에 합성한다."""
    W, H = src.size
    # 모델이 이미지를 조금 옮기거나 키웠으면 입력 좌표로 되돌린다
    edited = np.asarray(raw.resize((W, H), Image.LANCZOS)) if raw.size != (W, H) else np.asarray(raw)
    A, align = sift_similarity(np.asarray(src.convert("L")), cv2.cvtColor(edited, cv2.COLOR_RGB2GRAY))
    if A is not None:
        edited = cv2.warpAffine(edited, cv2.invertAffineTransform(A), (W, H), flags=cv2.INTER_LANCZOS4,
                                borderMode=cv2.BORDER_REPLICATE)
    base = np.asarray(src)
    mask = box_mask(W, H, tuple(box), feather) if box else np.ones((H, W), np.float32)
    # 바꾸지 않는 영역에서 색을 비교해 편집 결과의 색을 입력에 맞춘다
    edited, cm = match_colors(edited, base, mask == 0) if box else (edited, {})

    final = base.astype(np.float32) * (1 - mask[..., None]) + edited.astype(np.float32) * mask[..., None]
    return {"image": Image.fromarray(np.clip(final + 0.5, 0, 255).astype(np.uint8)), **align, **cm}


if __name__ == "__main__":
    main()
