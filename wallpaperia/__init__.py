import os
from pathlib import Path

# 모델 가중치 위치는 HF_HOME으로 정한다. 따로 지정하지 않았고 외장하드가 연결돼 있으면 그쪽 캐시를 쓴다.
_EXTERNAL_HF = Path("/Volumes/SAMSUNG/huggingface")
if "HF_HOME" not in os.environ and _EXTERNAL_HF.exists():
    os.environ["HF_HOME"] = str(_EXTERNAL_HF)

ROOT = Path(__file__).resolve().parent.parent
WALLPAPERS = Path(os.environ.get("WALLPAPERS", Path.home() / "Pictures" / "Wallpapers"))
SRC_DIR = WALLPAPERS / "src"  # 원본 이미지
OUT_DIR = WALLPAPERS / "out"  # 아웃페인팅 결과 (<모델>/<이름>.png)
LIVE_DIR = WALLPAPERS / "live"  # 라이브포토 결과
