"""생성된 영상이 '사진이 자연스럽게 살아난' 결과인지 수치로 잰다.

    uv run python -m wallpaperia.qa <video.mp4> ... [--faces faces.json]   # faces.json: tools/faces 출력

지표 (생성 해상도 기준, 절반 크기에서 계산):
  camera_px   : 첫 프레임 대비 화면 전체의 이동(카메라 흔들림·줌) 최댓값
  motion      : 카메라 이동을 뺀 뒤 프레임 간 움직임의 평균 (px/frame, 절반 크기)
  wild        : 크게 움직이는(> 2.5 px/frame) 픽셀 비율의 평균 — 사람이 돌아서거나 장면이 바뀌는 경우
  face_sim    : 얼굴마다 위치를 맞춘 뒤 잰 첫 프레임 대비 SSIM (원본 해상도, 가장 나쁜 얼굴) — 얼굴 변형
  color_shift : 화면 평균 색(LAB)의 첫 프레임 대비 최대 변화 — 노출·색 흔들림
  new_stuff   : 첫 프레임에 없던 것이 생긴 정도 — 카메라 보정 후 마지막 1/3 구간에서 첫 프레임과 크게 다른 영역의 비율
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_frames(path: Path) -> list[np.ndarray]:
    cap, frames = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return frames


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    blur = lambda x: cv2.GaussianBlur(x, (0, 0), 1.5)  # noqa: E731
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    return float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean())


def camera_transform(g0: np.ndarray, g: np.ndarray, sift, kp0, des0) -> np.ndarray | None:
    """첫 프레임 -> g 의 카메라 움직임 (이동·회전·균등 배율). SIFT + RANSAC이라 따로 움직이는 물체(가까운 총,
    사람)는 이상치로 빠지고, 가장 많은 점이 함께 움직이는 쪽(정지한 배경)만 잡힌다."""
    kp, des = sift.detectAndCompute(g, None)
    if des is None or des0 is None or len(kp) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des0, des, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None
    a = np.float32([kp0[m.queryIdx].pt for m in good])
    b = np.float32([kp[m.trainIdx].pt for m in good])
    A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    return A


def stabilize(frames: list[np.ndarray]) -> list[np.ndarray]:
    """카메라 움직임을 첫 프레임 기준으로 되돌린다. 화면 전체를 맞추는 방식(ECC)은 화면을 크게 차지하며 움직이는
    물체(가까운 총 등)에 끌려가 배경을 오히려 흔들기 때문에, 정지한 배경 점만 쓰는 SIFT + RANSAC으로 맞춘다."""
    h, w = frames[0].shape[:2]
    k = 0.5
    gray = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (int(w * k), int(h * k))) for f in frames]
    sift = cv2.SIFT_create(3000)
    kp0, des0 = sift.detectAndCompute(gray[0], None)
    out = [frames[0]]
    for f, g in zip(frames[1:], gray[1:]):
        A = camera_transform(gray[0], g, sift, kp0, des0)
        if A is None:
            out.append(f)
            continue
        A = A.astype(np.float32).copy()
        A[:, 2] /= k
        out.append(cv2.warpAffine(f, A, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REFLECT))
    return out


def face_similarity(full0: np.ndarray, fulls: list[np.ndarray], box: tuple[int, int, int, int]) -> float | None:
    """얼굴마다 위치·기울기·크기를 먼저 맞추고(ECC) 비교한다: 고개가 살짝 움직인 건 허용하고 생김새가 바뀐 것만 잡는다.
    원본 해상도에서 잰다. 반환: 프레임별 SSIM의 10% 분위수(한두 프레임 잡음에 덜 민감)."""
    x0, y0, x1, y1 = box
    h, w = full0.shape
    mw, mh = int((x1 - x0) * 0.35), int((y1 - y0) * 0.35)
    X0, Y0, X1, Y1 = max(0, x0 - mw), max(0, y0 - mh), min(w, x1 + mw), min(h, y1 + mh)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    ref = full0[Y0:Y1, X0:X1].astype(np.float32)
    inner = (slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0))
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    sims = []
    warp = np.eye(2, 3, dtype=np.float32)
    for f in fulls:
        cur = f[Y0:Y1, X0:X1].astype(np.float32)
        try:
            _, warp = cv2.findTransformECC(ref, cur, warp, cv2.MOTION_AFFINE, criteria, None, 5)
        except cv2.error:
            warp = np.eye(2, 3, dtype=np.float32)
        back = cv2.warpAffine(cur, warp, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT)
        sims.append(ssim(ref[inner], back[inner]))
    return float(np.percentile(sims, 10))


def measure(frames: list[np.ndarray], faces: list[list[int]] | None = None, face_scale: tuple[float, float] = (1, 1)
            ) -> dict:
    h, w = frames[0].shape[:2]
    k = 0.5
    gray = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (int(w * k), int(h * k))) for f in frames]
    sift = cv2.SIFT_create(3000)
    kp0, des0 = sift.detectAndCompute(gray[0], None)
    corners = np.array([[0, 0, 1], [gray[0].shape[1], 0, 1], [0, gray[0].shape[0], 1],
                        [gray[0].shape[1], gray[0].shape[0], 1]], np.float32).T
    warps, camera = [], 0.0
    for g in gray:
        A = camera_transform(gray[0], g, sift, kp0, des0)
        A = np.eye(2, 3, dtype=np.float32) if A is None else A.astype(np.float32)
        warps.append(A)
        camera = max(camera, float(np.abs(A @ corners - corners[:2]).max() / k))
    # 카메라 보정한 프레임 (첫 프레임 좌표)
    aligned = [cv2.warpAffine(g, wp, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REFLECT) for g, wp in zip(gray, warps)]
    mags, wild = [], []
    for a, b in zip(aligned[:-1], aligned[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        m = np.linalg.norm(flow, axis=-1)
        mags.append(float(m.mean()))
        wild.append(float((m > 2.5).mean()))
    lab = [cv2.cvtColor(f, cv2.COLOR_RGB2LAB).reshape(-1, 3).mean(0) for f in frames]
    color = float(max(np.linalg.norm(lab[i] - lab[0]) for i in range(len(lab))))
    tail = aligned[len(aligned) * 2 // 3:]
    novelty = float(np.mean([(cv2.GaussianBlur(np.abs(t.astype(np.float32) - aligned[0].astype(np.float32)), (0, 0), 3)
                              > 25).mean() for t in tail]))
    face_sim = None
    if faces:
        # 원본 해상도에서, 카메라 움직임을 되돌린 프레임으로
        full = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames]
        full_aligned = []
        for f, wp in zip(full, warps):
            W = wp.copy()
            W[:, 2] /= k
            full_aligned.append(cv2.warpAffine(f, W, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                               borderMode=cv2.BORDER_REFLECT))
        sims = []
        for l, t, r, b in faces:
            box = (int(l * face_scale[0]), int(t * face_scale[1]), int(r * face_scale[0]), int(b * face_scale[1]))
            s_ = face_similarity(full_aligned[0], full_aligned[1:], box)
            if s_ is not None:
                sims.append(s_)
        face_sim = float(min(sims)) if sims else None
    return {"camera_px": round(camera, 1), "motion": round(float(np.mean(mags)), 3),
            "wild": round(float(np.mean(wild)), 4), "face_sim": None if face_sim is None else round(face_sim, 3),
            "color_shift": round(color, 2), "new_stuff": round(novelty, 4)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+", type=Path)
    p.add_argument("--faces", type=Path, help="tools/faces 출력 JSON (원본 해상도 얼굴 상자)")
    args = p.parse_args()
    faces, full = None, None
    if args.faces:
        info = json.loads(args.faces.read_text())
        faces, full = info["faces"], (info["width"], info["height"])
    for v in args.videos:
        fr = read_frames(v)
        scale = (fr[0].shape[1] / full[0], fr[0].shape[0] / full[1]) if full else (1, 1)
        print(json.dumps({"video": str(v), **measure(fr, faces, scale)}, ensure_ascii=False), flush=True)
