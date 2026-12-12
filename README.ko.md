# wallpaperia

[English](README.md)

어떤 이미지든 Apple Silicon에서 로컬로 iPhone 배경화면으로 만든다.

1. iPhone 17 크기(1206×2622)로 **아웃페인팅**한다.
2. 필요하면 일부 영역만 **편집**한다.
3. 잠금화면에서 움직이는 **라이브포토**로 만든다.

<p align="center">
  <img src="docs/live_1.gif" width="240">
  <img src="docs/live_2.gif" width="240">
  <img src="docs/live_3.gif" width="240">
</p>
<p align="center"><sub>잠금화면 재생 근사: 키 사진 앞 0.5초를 3배 느리게 재생한 뒤 정지.</sub></p>

## 준비

```bash
uv sync
uv run python -m wallpaperia.download          # 또는: flux2-lora flux3 qwen21 ltx
```

- 가중치는 Hugging Face 캐시에 받는다. 다른 드라이브에 두려면 `HF_HOME`을 지정한다.
- 이미지는 `WALLPAPERS` 아래에 둔다(기본 `~/Pictures/Wallpapers`). 입력은 `src/`, 결과는 `out/`과 `live/`다.
- `ffmpeg`과 Xcode 명령줄 도구가 필요하다. Swift 도구는 처음 쓸 때 컴파일된다.

## 아웃페인팅

```bash
uv run python -m wallpaperia.outpaint                      # src/의 모든 이미지, 모든 모델
uv run python -m wallpaperia.outpaint -m flux3 -i 3.jpeg
```

- **모델:** `flux2-lora`(FLUX.2 klein 4B + fal 아웃페인트 LoRA), `flux3`(FLUX 3 Image Klein), `qwen21`(Qwen-Image 2.1).
- **방식:** 이미지를 초록 캔버스에 올려 넣는다. 모델이 초록 영역을 채우면 원본 픽셀을 다시 합성한다. 모델이 원본을 옮기거나 키우면 SIFT로 맞추고, 색이 어긋나면 LAB로 맞춘다.
- **결과:** `out/<모델>/<이름>.png`. 모델별 비교 시트는 `out/compare/`에 저장된다.

![](docs/outpaint_1.png)
![](docs/outpaint_2.png)
![](docs/outpaint_3.png)

## 일부 영역 편집

```bash
uv run python -m wallpaperia.edit /path/to/wallpaper.png "Replace her shorts with long black leather pants" --box 560 1550 960 2140
```

상자 안만 바뀐다. 모델 출력은 입력에 위치와 색을 맞춰서 합성한다.

<img src="docs/edit_2.png" width="480">

## 라이브포토 배경화면

```bash
uv run python -m wallpaperia.alive /path/to/photo.jpg      # 또는 qwen21/3 (= out/qwen21/3.png)
```

사진 한 장에 약 6분 걸린다. 순서는 다음과 같다.

1. 로컬 VLM(Qwen3-VL-4B)이 프롬프트를 쓴다. 작은 자연스러운 움직임, 정지한 인물, 고정 카메라가 조건이다.
2. LTX-2.5 distilled로 2.4초 후보 4개를 만든다. 첫 프레임은 사진이고, 클립 *바로 뒤*에 약한 guide를 걸어 움직임이 사진 쪽으로 돌아오게 한다.
3. 카메라 흔들림, 얼굴 변형, 색 흔들림, 새로 생긴 것, 움직임 양으로 채점해 가장 나은 후보를 고른다(`qa.py`).
4. 흔들림과 색을 보정하고, 잠금화면에 맞게 시간 순서를 다시 짠다(아래 참고).
5. `live/<이름>_alive.pvt`로 묶는다. **이 파일 하나만** AirDrop한 뒤 배경화면으로 설정하고 라이브포토 버튼을 켠다.

`_preview.mp4`는 영상 전체이고, `_lock_preview.mp4`는 잠금화면에서 보이는 모습을 흉내 낸 것이다.

### 잠금화면 조건 (실기기에서 확인)

- **재생 구간:** 깨울 때 키 사진 직전 약 0.3~0.5초만 슬로모션으로 재생하고 키 사진에서 멈춘다. `livetest.py`로 재생 시각이 찍힌 라이브포토를 만들어 확인했다. 그래서 3초 영상을 이렇게 짠다.
  - 0~0.9초: 움직임
  - 0.9~1.5초: 같은 움직임을 빠르게 거꾸로 재생해 정확히 사진에 내려앉는다
  - 1.5초: 키 사진
  - 1.5초 이후: 사진 그대로 정지

  사진 앱은 영상 전체를 정상 속도로 재생하기 때문에 빠르게 보인다.
- **밝기:** Apple은 Rec.709 영상을 감마 약 1.96으로 보여준다. 그래서 영상이 sRGB 사진보다 밝게 보이고, 영상에서 사진으로 넘어갈 때 밝기가 튄다. `livephoto.encode`가 이 차이를 미리 보정한다.
- **AirDrop:** HEIC와 MOV를 따로 보내면 사진과 영상 두 개로 들어간다. `.pvt` 묶음(HEIC + MOV + `metadata.plist`)으로 보내면 라이브포토 한 장으로 들어간다.
- **파일 형식**(`tools/livephoto.swift`, 형식은 LivePaper(MIT)를 따랐다):
  - HEVC 8비트, 30fps, 긴 변 1920 이하.
  - HEIC와 MOV의 식별자가 같아야 한다.
  - 프레임마다 `live-photo-info`가 있어야 하고, 정지 시점(still-image-time)은 0.5초 이후여야 한다.

## 코드

| 파일 | 역할 |
|---|---|
| `outpaint.py`, `backends.py`, `canvas.py` | 아웃페인팅: 모델, 배치, 정렬, 합성 |
| `edit.py` | 영역 편집 |
| `alive.py` | 사진 → 라이브포토 파이프라인 |
| `motionprompt.py` | VLM 움직임 프롬프트 |
| `qa.py` | 후보 지표, 흔들림 보정 |
| `livephoto.py` | 인코딩, HEIC/MOV 패키징, `.pvt` 묶음 (CLI: 이미 있는 쌍 묶기) |
| `livetest.py` | 잠금화면 재생 구간 테스트 |
| `download.py` | 모델 받기 |
| `tools/*.swift` | `livephoto`(HEIC+MOV 생성), `checklive`(검사), `faces`(Vision 얼굴 위치) |
