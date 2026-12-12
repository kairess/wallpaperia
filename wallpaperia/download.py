"""모델 가중치를 HF 캐시(기본: 외장하드)로 받는다.

    uv run python -m wallpaperia.download                # 전부
    uv run python -m wallpaperia.download flux3 ltx      # 일부만
"""

import os
import sys
import time
from pathlib import Path

from huggingface_hub import constants, snapshot_download

DIFFUSERS = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"]

# 이름 -> [(저장소, 받을 파일 패턴(None = 전부), 뺄 파일 패턴)]
DOWNLOADS: dict[str, list[tuple[str, list[str] | None, list[str] | None]]] = {
    # FLUX.2 [klein] base 4B + fal 아웃페인트 LoRA
    "flux2-lora": [("black-forest-labs/FLUX.2-klein-base-4B", DIFFUSERS, None),
                   ("fal/flux-2-klein-4B-outpaint-lora", ["flux-outpaint-lora.safetensors"], None)],
    # FLUX 3 Image Klein + 필수 프롬프트 업샘플러 (text_encoder = Qwen3-VL-4B, alive의 VLM으로도 쓴다)
    "flux3": [("black-forest-labs/flux-3-image-klein",
               ["modular_model_index.json", "transformer/*", "text_encoder/*", "vae/*"], None),
              ("black-forest-labs/flux-3-image-klein-pup", ["*.json", "*.jinja", "model.safetensors"], None)],
    # Qwen-Image 2.1 (편집도 같은 체크포인트)
    "qwen21": [("Qwen/Qwen-Image-2.1", DIFFUSERS + ["processor/*"], None)],
    # LTX-2.5 22B MLX: distilled만 쓰므로 dev 트랜스포머(35GB)와 distilled LoRA(8GB)는 받지 않는다
    "ltx": [("dgrauet/ltx-2.5-mlx", None, ["transformer-dev.safetensors", "*distilled-lora*"])],
}


def cached(repo: str, name: str) -> Path:
    """HF 캐시에 받아 둔 저장소의 스냅샷 폴더. 없으면 받는 방법을 알려 주고 끝낸다."""
    folder = Path(constants.HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}"
    ref = folder / "refs" / "main"
    snaps = [folder / "snapshots" / ref.read_text().strip()] if ref.exists() else sorted(folder.glob("snapshots/*"))
    if not snaps or not snaps[0].exists():
        raise SystemExit(f"{repo} 가중치가 없다: uv run python -m wallpaperia.download {name}")
    return snaps[0]


def main(names: list[str]) -> None:
    print(f"HF_HOME={os.environ['HF_HOME']}", flush=True)
    for name in names or list(DOWNLOADS):
        for repo, allow, ignore in DOWNLOADS[name]:
            t0 = time.time()
            print(f"[{name}] {repo} 받는 중...", flush=True)
            path = snapshot_download(repo, allow_patterns=allow, ignore_patterns=ignore)
            print(f"[{name}] {repo} 완료 ({time.time() - t0:.0f}s) -> {path}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
