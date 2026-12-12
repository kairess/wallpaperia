"""사진 한 장 -> iPhone 잠금화면에서 살아 움직이는 Live Photo.

    uv run python -m wallpaperia.alive /path/to/photo.jpg
    uv run python -m wallpaperia.alive qwen21/3            # out/qwen21/3.png

1. 맞추기   iPhone 화면 비율에 맞게 가운데를 잘라 맞춘다.
2. 프롬프트 로컬 VLM(Qwen3-VL-4B)이 사진에서 실제로 일어날 법한 작은 움직임과 고정 카메라를 담은 프롬프트를 쓴다.
3. 후보     LTX-2.5 distilled로 첫 프레임을 사진에 고정한 2.4초 영상을 여러 개 만든다.
            원본을 클립 '바깥'(끝 뒤 0.5~1.5초)에 guide로 약하게 걸어, 자유롭게 움직이되 원본 쪽으로 당겨지게 한다.
4. 채점     카메라 흔들림·얼굴 변형·색 흔들림·새로 생긴 것·과한/없는 움직임으로 거르고 고른다 (wallpaperia.qa).
5. 타임라인 잠금화면은 깨울 때 키 사진 직전 약 0.3~0.5초만 느리게 재생하고 키 사진에서 멈춘다
            (wallpaperia.livetest로 실기기 측정). 그래서 3초 영상을 이렇게 짠다:
              0.0~0.9초  원본에서 출발해 움직임이 가장 큰 순간까지 (사진 앱에서만 보임)
              0.9~1.5초  같은 움직임을 빠르게 거꾸로 -> 1.5초에 정확히 원본 (잠금화면이 재생하는 부분)
              1.5~3.0초  원본 그대로 (키 사진 1.5초)
6. 패키징   HEIC + MOV + .pvt (AirDrop은 .pvt 하나만 보낸다)

결과: <WALLPAPERS>/live/<이름>_alive.pvt, .HEIC, .MOV, _preview.mp4(영상 전체), _lock_preview.mp4(잠금화면 근사)
      live/work/<이름>_alive/: prompt.json, cand_*.mp4(재실행 시 재사용), candidates.jpg, report.json
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from wallpaperia import LIVE_DIR, OUT_DIR
from wallpaperia.canvas import DEVICES, match_colors
from wallpaperia.download import cached
from wallpaperia.livephoto import MOVIE_FPS, contact_sheet, encode, package, run_tool
from wallpaperia.qa import measure, read_frames, stabilize

GEN_FPS = 24
# 탈락 기준 (좋은 결과: camera 1.3px, face 0.86~0.96, color 1.1, new 0.001 / 망가진 결과: face 0.64~0.65).
# 카메라·색 흔들림은 후처리에서 되돌리므로 극단적인 경우만 거른다.
LIMITS = {"camera_px": 40.0, "face_sim": 0.70, "color_shift": 25.0, "new_stuff": 0.05, "wild": 0.02}
MOTION_MIN, MOTION_TARGET = 0.022, 0.08  # MOTION_MIN보다 작으면 사실상 정지 (정지 결과 0.016~0.019)
# distilled에는 CFG가 없어 NAG로 네거티브를 건다. 너무 넓게 막으면 바람 같은 움직임까지 사라진다.
NEGATIVE = ("camera movement, camera pan, zoom in, zoom out, dolly, handheld camera, scene cut, transition, "
            "head turning, turning around, walking, talking, changing expression, morphing face, new objects")
# 후보별 (이름, 클립 끝 뒤 guide 위치(초), guide 강도). 클립 안 앵커는 0.3만 걸어도 정지하고, 앵커가 없으면
# 카메라가 움직이거나 고개를 돌린다.
STRATEGIES = [("after0.5s@0.5", 0.5, 0.5), ("after1s@0.6", 1.0, 0.6), ("after0.5s@0.4", 0.5, 0.4),
              ("after1s@0.5", 1.0, 0.5), ("after0.5s@0.6", 0.5, 0.6), ("after1.5s@0.5", 1.5, 0.5)]
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"


def resolve_image(spec: str) -> Path:
    p = Path(spec)
    if p.exists():
        return p
    p = OUT_DIR / f"{spec}.png"  # 예: qwen21/3
    if not p.exists():
        raise SystemExit(f"이미지를 찾을 수 없음: {spec}")
    return p


def fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """비율이 다르면 가운데를 잘라 맞춘 뒤 size로."""
    w, h = image.size
    tw, th = size
    if abs(w / h - tw / th) > 0.01:
        if w / h > tw / th:
            nw = round(h * tw / th)
            image = image.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
        else:
            nh = round(w * th / tw)
            image = image.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return image.resize(size, Image.LANCZOS)


def judge(m: dict) -> tuple[bool, float, list[str]]:
    """(통과 여부, 점수(클수록 좋음), 탈락 사유)"""
    reasons = []
    if m["camera_px"] > LIMITS["camera_px"]:
        reasons.append(f"카메라 흔들림 {m['camera_px']}px")
    if m["face_sim"] is not None and m["face_sim"] < LIMITS["face_sim"]:
        reasons.append(f"얼굴 변형 (유사도 {m['face_sim']})")
    if m["color_shift"] > LIMITS["color_shift"]:
        reasons.append(f"색 흔들림 {m['color_shift']}")
    if m["new_stuff"] > LIMITS["new_stuff"]:
        reasons.append(f"새로 생긴 것 {m['new_stuff'] * 100:.1f}%")
    if m["wild"] > LIMITS["wild"]:
        reasons.append(f"큰 움직임 {m['wild'] * 100:.1f}%")
    if m["motion"] < MOTION_MIN:
        reasons.append(f"거의 정지 (움직임 {m['motion']})")
    # 목표 움직임에 가까울수록, 카메라·얼굴·색이 안정적일수록 높다
    score = -abs(np.log(max(m["motion"], 1e-3) / MOTION_TARGET))
    score -= 0.5 * m["camera_px"] / LIMITS["camera_px"]
    score -= 0.5 * m["color_shift"] / LIMITS["color_shift"]
    score -= 4.0 * m["new_stuff"]
    if m["face_sim"] is not None:
        score -= 2.0 * (1 - m["face_sim"])
    return not reasons, float(score), reasons


def generate_candidates(args, work: Path, prompt: str, size: tuple[int, int], faces: dict) -> list[dict]:
    """후보 영상을 만들고(있으면 재사용) 채점한다."""
    gw, gh = size
    still = str(work / "still_gen.png")
    face_scale = (gw / faces["width"], gh / faces["height"])
    exe = str(Path(sys.executable).parent / "ltx-2-mlx")
    pack = cached("dgrauet/ltx-2.5-mlx", "ltx")
    cands = []
    for k in range(args.candidates):
        seed = args.seed + k
        strategy, offset_s, strength = STRATEGIES[k % len(STRATEGIES)]
        out = work / f"cand_{seed}_{strategy}.mp4"
        if not out.exists():
            t0 = time.time()
            # guide 인덱스가 프레임 수 이상이면 클립 뒤에 놓인다
            cmd = [exe, "generate", "--distilled", "--model", str(pack), "--image", still, "0", "1.0",
                   "--image", still, str(args.frames - 1 + round(offset_s * GEN_FPS)), str(strength), "guide",
                   "-p", prompt, "-W", str(gw), "-H", str(gh), "-f", str(args.frames), "--frame-rate", str(GEN_FPS),
                   "--seed", str(seed), "--no-audio", "--nag", "--negative-prompt", NEGATIVE, "-o", str(out)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[cand {seed} {strategy}] {time.time() - t0:.0f}s", flush=True)
        m = measure(read_frames(out), faces["faces"], face_scale)
        ok, score, reasons = judge(m)
        cands.append({"seed": seed, "strategy": strategy, "file": str(out), "metrics": m, "ok": ok,
                      "score": round(score, 3), "reasons": reasons})
        print(f"[cand {seed} {strategy}] {'통과' if ok else '탈락'} 점수 {score:.2f} {m} {reasons}", flush=True)
    return cands


def candidate_sheet(cands: list[dict], still: np.ndarray, path: Path) -> None:
    """후보별: 1.2초 프레임 + 움직임 지도 + 점수."""
    tw = 220
    th = round(still.shape[0] * tw / still.shape[1])
    font = ImageFont.truetype(FONT, 15)
    sheet = Image.new("RGB", (len(cands) * (2 * tw + 12) - 12, th + 92), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    for k, c in enumerate(cands):
        fr = read_frames(Path(c["file"]))
        mid = fr[min(len(fr) - 1, int(1.2 * GEN_FPS))]
        diff = np.max([np.abs(f.astype(np.int16) - fr[0].astype(np.int16)).mean(-1) for f in fr[::3]], axis=0)
        heat = cv2.applyColorMap(np.clip(diff * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        x = k * (2 * tw + 12)
        sheet.paste(Image.fromarray(mid).resize((tw, th)), (x, 0))
        sheet.paste(Image.fromarray(np.ascontiguousarray(heat)).resize((tw, th)), (x + tw, 0))
        m = c["metrics"]
        tag = "✓ 선택" if c.get("chosen") else ("통과" if c["ok"] else "탈락")
        lines = [f"{c['strategy']} / seed {c['seed']}  {tag}  점수 {c['score']:.2f}",
                 f"움직임 {m['motion']}  카메라 {m['camera_px']}px  얼굴 {m['face_sim']}",
                 f"색 {m['color_shift']}  새것 {m['new_stuff'] * 100:.1f}%  큰움직임 {m['wild'] * 100:.1f}%",
                 ", ".join(c["reasons"])[:48]]
        for j, line in enumerate(lines):
            draw.text((x + 4, th + 4 + j * 21), line, fill=(255, 255, 255), font=font)
    sheet.save(path, quality=88)


def peak_motion(frames: list[np.ndarray], still: np.ndarray, max_seconds: float, min_seconds: float = 0.6) -> float:
    """원본에서 가장 멀어지는 시점 (초, min_seconds~max_seconds 사이)."""
    ref = still.astype(np.float32)
    dist = [float(np.abs(f.astype(np.float32) - ref).mean()) for f in frames]
    hi = min(len(frames) - 1, round(max_seconds * GEN_FPS))
    lo = min(hi, round(min_seconds * GEN_FPS))
    return (lo + int(np.argmax(dist[lo:hi + 1]))) / GEN_FPS


def lock_timeline(frames: list[np.ndarray], length: float, key: float, span: float, settle: float
                  ) -> tuple[list[np.ndarray], int]:
    """GEN_FPS 움직임(frames[0] = 원본) -> MOVIE_FPS 타임라인과 키 프레임 번호.

    0 ~ key-span    움직임 0 -> settle초
    key-span ~ key  같은 움직임 settle초 -> 0 (거꾸로, 빠르게): 크로스페이드 없이 원본에 정확히 내려앉는다
    key ~ length    원본 그대로
    """
    settle = min(settle, (len(frames) - 1) / GEN_FPS)
    n, key_index = round(length * MOVIE_FPS), round(key * MOVIE_FPS)
    out = []
    for i in range(n):
        t = i / MOVIE_FPS
        if i >= key_index:
            s = 0.0
        elif t <= key - span:
            s = settle * t / (key - span)
        else:
            s = settle * (key - t) / span
        x = s * GEN_FPS
        i0 = min(int(x), len(frames) - 1)
        i1 = min(i0 + 1, len(frames) - 1)
        w = x - i0
        if w < 1e-3 or i0 == i1:
            out.append(frames[i0])
        else:
            mix = frames[i0].astype(np.float32) * (1 - w) + frames[i1].astype(np.float32) * w
            out.append(np.clip(mix + 0.5, 0, 255).astype(np.uint8))
    return out, key_index


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", help="사진 경로, 또는 out 기준 '<모델>/<번호>'")
    p.add_argument("--name", help="결과 이름 (기본: 파일 이름)")
    p.add_argument("--device", choices=list(DEVICES), default="iphone17")
    p.add_argument("--prompt", help="움직임 프롬프트를 직접 준다 (없으면 VLM이 쓴다)")
    p.add_argument("--candidates", type=int, default=4)
    p.add_argument("--seed", type=int, default=0, help="첫 후보의 시드 (seed, seed+1, ...)")
    p.add_argument("--frames", type=int, default=57, help="생성 프레임 (8k+1, 57 = 24fps에서 2.4초)")
    p.add_argument("--gen", default="704x1536", help="LTX 생성 해상도")
    p.add_argument("--length", type=float, default=3.0, help="영상 길이 (초)")
    p.add_argument("--key", type=float, default=1.5, help="키 사진 시점 (초, 0.5 이상)")
    p.add_argument("--settle", type=float, help="키 사진 앞에 거꾸로 압축해 넣을 움직임 길이 (초, 기본: 가장 큰 순간까지)")
    p.add_argument("--settle-span", type=float, default=0.6, help="키 사진 앞에서 원본으로 돌아오는 구간 (초)")
    args = p.parse_args()

    src = resolve_image(args.image)
    name = (args.name or (src.stem if Path(args.image).exists() else f"{src.stem}_{src.parent.name}")) + "_alive"
    work = LIVE_DIR / "work" / name
    work.mkdir(parents=True, exist_ok=True)
    gw, gh = map(int, args.gen.split("x"))
    t_start = time.time()

    # 1. 맞추기
    still_full = fit(Image.open(src).convert("RGB"), DEVICES[args.device])
    still_full.save(work / "still.png")
    still_full.resize((gw, gh), Image.LANCZOS).save(work / "still_gen.png")
    sg = np.asarray(Image.open(work / "still_gen.png"))
    faces = run_tool("faces", work / "still.png")

    # 2. 프롬프트 (prompt.json이 있으면 재사용)
    prompt_file = work / "prompt.json"
    if args.prompt:
        pr = {"prompt": args.prompt, "source": "user"}
    elif prompt_file.exists():
        pr = json.loads(prompt_file.read_text())
    else:
        from wallpaperia.motionprompt import write_prompt
        pr = {**write_prompt(still_full), "source": "vlm"}
    prompt_file.write_text(json.dumps(pr, ensure_ascii=False, indent=2))
    print(f"[prompt] {pr['prompt']}", flush=True)

    # 3·4. 후보 생성과 채점
    cands = generate_candidates(args, work, pr["prompt"], (gw, gh), faces)
    passing = [c for c in cands if c["ok"]]
    best = max(passing or cands, key=lambda c: c["score"])
    best["chosen"] = True
    candidate_sheet(cands, sg, work / "candidates.jpg")
    if not passing:
        print("[warn] 기준을 통과한 후보가 없어 가장 나은 후보를 쓴다 (--candidates를 늘리거나 --prompt 조정)", flush=True)

    # 5. 카메라·색 안정화 -> 잠금화면 타임라인
    frames = stabilize(read_frames(Path(best["file"])))
    frames = [match_colors(f, sg, np.ones(sg.shape[:2], bool))[0] for f in frames]
    frames[0] = sg.copy()
    settle = args.settle or peak_motion(frames, sg, max_seconds=4 * args.settle_span)
    seq, key_index = lock_timeline(frames, args.length, args.key, args.settle_span, settle)
    encode(seq, MOVIE_FPS, work / "movie.mov")
    encode(seq, MOVIE_FPS, LIVE_DIR / f"{name}_preview.mp4", codec="h264")
    window = seq[key_index - round(0.5 * MOVIE_FPS):key_index + 1]  # 잠금화면 근사: 키 앞 0.5초를 3배 느리게 + 정지
    encode(window + [sg] * 10, MOVIE_FPS / 3, LIVE_DIR / f"{name}_lock_preview.mp4", codec="h264")
    contact_sheet(seq, sg, MOVIE_FPS, work / "sheet.jpg")

    # 6. 패키징
    live = package(work / "still.png", work / "movie.mov", LIVE_DIR, name, key_index / MOVIE_FPS)
    report = {"name": name, "source": str(src), "prompt": pr, "candidates": cands, "chosen_seed": best["seed"],
              "passed": bool(passing), "settle_seconds": round(settle, 2), "live_photo": live,
              "seconds_total": round(time.time() - t_start)}
    (work / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps({"pvt": live["pvt"], "chosen_seed": best["seed"], "passed": bool(passing),
                      "ids_match": live["ids_match"], "still_time": live["still_time"],
                      "seconds": report["seconds_total"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
