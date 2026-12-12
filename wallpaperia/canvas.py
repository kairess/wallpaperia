"""배경화면 캔버스 배치, 초록 테두리 입력 만들기, 원본 픽셀 재합성."""

import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

GREEN = (0, 255, 0)

# 세로 방향 배경화면 해상도 (Apple 사양)
DEVICES = {
    "iphone17": (1206, 2622),
    "iphone17-pro": (1206, 2622),
    "iphone17-air": (1260, 2736),
    "iphone17-pro-max": (1320, 2868),
}


@dataclass(frozen=True)
class Layout:
    """최종 해상도 좌표계에서 원본 이미지가 놓이는 위치."""

    width: int
    height: int
    box: tuple[int, int, int, int]  # 원본이 놓인 사각형 (left, top, right, bottom), 캔버스 밖으로 나갈 수 있음

    @property
    def visible_box(self) -> tuple[int, int, int, int]:
        l, t, r, b = self.box
        return max(l, 0), max(t, 0), min(r, self.width), min(b, self.height)

    def filled_ratio(self) -> float:
        l, t, r, b = self.visible_box
        return 1 - (r - l) * (b - t) / (self.width * self.height)


def make_layout(src: Image.Image, width: int, height: int, zoom: float = 1.0, anchor: float = 0.5) -> Layout:
    """원본 전체가 보이도록(contain) 맞춘 뒤 zoom 배 확대한다. zoom>1이면 넘치는 쪽이 잘린다.

    anchor: 남는 공간에서 원본의 위치 (0=위/왼쪽, 0.5=가운데, 1=아래/오른쪽).
    """
    scale = min(width / src.width, height / src.height) * zoom
    pw, ph = round(src.width * scale), round(src.height * scale)
    left = round((width - pw) * 0.5) if pw >= width else round((width - pw) * anchor)
    top = round((height - ph) * 0.5) if ph >= height else round((height - ph) * anchor)
    return Layout(width, height, (left, top, left + pw, top + ph))


def gen_size(width: int, height: int, megapixels: float, multiple: int = 32) -> tuple[int, int]:
    """최종 비율에 가장 가까운, multiple의 배수인 생성 해상도."""
    ratio = width / height
    w = math.sqrt(megapixels * 1e6 * ratio)
    h = w / ratio
    return max(multiple, round(w / multiple) * multiple), max(multiple, round(h / multiple) * multiple)


def place(src: Image.Image, layout: Layout, size: tuple[int, int], fill=GREEN) -> Image.Image:
    """size 해상도의 캔버스에 원본을 배치하고 나머지는 fill 색으로 채운다."""
    sx, sy = size[0] / layout.width, size[1] / layout.height
    l, t, r, b = layout.box
    box = (round(l * sx), round(t * sy), round(r * sx), round(b * sy))
    canvas = Image.new("RGB", size, fill)
    resized = src.convert("RGB").resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS)
    canvas.paste(resized, box[:2])
    return canvas


def planned_matrix(src: Image.Image, layout: Layout) -> np.ndarray:
    """원본 픽셀 좌표 -> 최종 캔버스 좌표 (계획한 배치 그대로)."""
    l, t, r, b = layout.box
    return np.array([[(r - l) / src.width, 0, l], [0, (b - t) / src.height, t]], dtype=np.float64)


def sift_similarity(a: np.ndarray, g: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """회색조 이미지 a -> g 로 가는 이동·회전·균등 배율 행렬(2x3)을 SIFT + RANSAC으로 추정한다."""
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(a, None)
    kg, dg = sift.detectAndCompute(g, None)
    if da is None or dg is None or len(ka) < 20 or len(kg) < 20:
        return None, {"align": "no-features"}
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, dg, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None, {"align": "few-matches", "matches": len(good)}
    pa = np.float32([ka[m.queryIdx].pt for m in good])
    pg = np.float32([kg[m.trainIdx].pt for m in good])
    A, inliers = cv2.estimateAffinePartial2D(pa, pg, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return None, {"align": "ransac-failed"}
    n_in = int(inliers.sum())
    scale = float(np.hypot(A[0, 0], A[1, 0]))
    angle = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    info = {"align_inliers": n_in, "align_scale": round(scale, 3), "align_angle": round(angle, 2)}
    if n_in < 25 or n_in / len(good) < 0.25 or not (0.7 < scale < 1.45) or abs(angle) > 3:
        return None, {**info, "align": "rejected"}
    return A, {**info, "align": "ok"}


def estimate_matrix(generated: Image.Image, src: Image.Image, layout: Layout) -> tuple[np.ndarray | None, dict]:
    """편집 모델은 원본을 조금 옮기거나 키워서 그리기도 한다. 생성 결과 안에서 원본이 실제로 그려진
    위치를 SIFT 특징점 + RANSAC(이동·회전·균등 배율)으로 찾아 원본 -> 최종 캔버스 행렬을 돌려준다."""
    gw, gh = generated.size
    # 생성 해상도에서 원본이 차지할 크기로 맞춰 특징점을 찾는다
    l, t, r, b = layout.box
    k = (r - l) * gw / layout.width / src.width
    small = src.convert("L").resize((max(1, round(src.width * k)), max(1, round(src.height * k))), Image.LANCZOS)
    A, info = sift_similarity(np.asarray(small), np.asarray(generated.convert("L")))
    if A is None:
        return None, info

    # 원본 픽셀 -> 축소 원본(k) -> 생성 해상도(A) -> 최종 해상도
    to_small = np.array([[k, 0, 0], [0, k, 0], [0, 0, 1]])
    to_final = np.array([[layout.width / gw, 0, 0], [0, layout.height / gh, 0], [0, 0, 1]])
    M = (to_final @ np.vstack([A, [0, 0, 1]]) @ to_small)[:2]
    shift = M[:, 2] - planned_matrix(src, layout)[:, 2]
    return M, {**info, "align": "ok", "align_shift_px": [round(float(s)) for s in shift]}


def warped_mask(M: np.ndarray, src: Image.Image, width: int, height: int, feather: int) -> np.ndarray:
    """원본이 놓이는 영역=1. 생성 영역과 맞닿은 경계만 안쪽으로 feather 픽셀 블렌딩 (캔버스 가장자리는 그대로)."""
    hard = cv2.warpAffine(np.full((src.height, src.width), 255, np.uint8), M, (width, height), flags=cv2.INTER_NEAREST)
    if feather <= 0:
        return hard.astype(np.float32) / 255
    p = feather + 2
    padded = cv2.copyMakeBorder(hard, p, p, p, p, cv2.BORDER_CONSTANT, value=255)  # 캔버스 밖은 원본으로 간주
    eroded = cv2.erode(padded, np.ones((2 * feather + 1, 2 * feather + 1), np.uint8))
    soft = cv2.GaussianBlur(eroded, (0, 0), feather / 2)[p:-p, p:-p]
    return np.minimum(soft, hard).astype(np.float32) / 255


def match_colors(full: np.ndarray, orig: np.ndarray, region: np.ndarray) -> tuple[np.ndarray, dict]:
    """모델이 다시 그린 원본 영역(region)과 실제 원본의 LAB 평균·표준편차를 비교해,
    생성 이미지 전체의 색을 원본 쪽으로 옮긴다 (채널별 선형 보정, 과보정 방지용 범위 제한)."""
    if region.sum() < 1000:
        return full, {"color_match": "skipped"}
    g = cv2.cvtColor(full, cv2.COLOR_RGB2LAB).astype(np.float32)
    o = cv2.cvtColor(orig, cv2.COLOR_RGB2LAB).astype(np.float32)
    stats = []
    for c in range(3):
        gm, gs = g[..., c][region].mean(), g[..., c][region].std() + 1e-3
        om, os_ = o[..., c][region].mean(), o[..., c][region].std() + 1e-3
        a = float(np.clip(os_ / gs, 0.75, 1.33))
        b = float(om - a * gm)
        g[..., c] = g[..., c] * a + b
        stats.append([round(a, 3), round(b, 1)])
    out = cv2.cvtColor(np.clip(g + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out, {"color_match": stats}


def _h(M: np.ndarray) -> np.ndarray:
    return np.vstack([M, [0, 0, 1]])


def _covers(T: np.ndarray, width: int, height: int, tol: float) -> bool:
    """T로 옮긴 width x height 이미지가 같은 크기의 화면을 (tol 픽셀 오차 안에서) 전부 덮는지."""
    corners = T @ np.array([[0, width, 0, width], [0, 0, height, height], [1, 1, 1, 1]], dtype=np.float64)
    xs, ys = corners[0], corners[1]
    return xs.min() <= tol and ys.min() <= tol and xs.max() >= width - tol and ys.max() >= height - tol


def composite(generated: Image.Image, src: Image.Image, layout: Layout, feather: int = 24,
              align: bool = True, color_match: bool = True) -> tuple[Image.Image, dict]:
    """생성 결과를 최종 해상도로 올리고, 원본 영역은 원본 픽셀로 되돌린다.

    align=True면 모델이 원본을 그린 위치·배율을 찾아 둘을 맞춘다.
      - 모델 출력을 움직여 원본을 계획한 자리에 둘 수 있으면 그렇게 한다 (모델이 원본을 작게 그려
        옆에 원본에 없던 띠를 만든 경우, 그 띠는 화면 밖으로 밀려난다).
      - 모델이 원본을 크게 그려 그렇게 하면 화면 가장자리가 비는 경우에는, 모델이 그린 자리에 원본을 붙인다.
    color_match=True면 생성 영역의 색을 원본에 맞춘다 (원본 픽셀은 그대로)."""
    W, H = layout.width, layout.height
    full = np.asarray(generated.convert("RGB").resize((W, H), Image.LANCZOS))
    M_plan = planned_matrix(src, layout)
    M, info = estimate_matrix(generated, src, layout) if align else (None, {"align": "off"})
    if M is None:
        M = M_plan
    else:
        # 모델 출력 좌표 -> 계획 좌표. 이렇게 옮긴 모델 출력이 화면을 다 덮으면 계획한 배치를 쓴다
        T = _h(M_plan) @ np.linalg.inv(_h(M))
        if _covers(T, W, H, tol=4):
            full = cv2.warpAffine(full, T[:2], (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
            M, info = M_plan, {**info, "placement": "planned"}
        else:
            info = {**info, "placement": "model"}
    orig = cv2.warpAffine(np.asarray(src.convert("RGB")), M, (W, H), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REPLICATE)
    m = warped_mask(M, src, W, H, feather)
    if color_match:
        # 정렬 오차가 섞이지 않게 원본 영역 안쪽(완전히 원본인 곳)만 비교한다
        full, cm = match_colors(full, orig, m >= 0.999)
        info = {**info, **cm}
    out = orig.astype(np.float32) * m[..., None] + full.astype(np.float32) * (1 - m[..., None])
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)), info
