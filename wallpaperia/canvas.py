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


def sift_matches(a: np.ndarray, g: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict]:
    """회색조 이미지 a, g 사이의 SIFT 대응점 (a 좌표, g 좌표). ratio test를 통과한 것만."""
    sift = cv2.SIFT_create(nfeatures=4000)
    ka, da = sift.detectAndCompute(a, None)
    kg, dg = sift.detectAndCompute(g, None)
    if da is None or dg is None or len(ka) < 20 or len(kg) < 20:
        return None, {"align": "no-features"}
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, dg, k=2)
    good = [m for m, n in (p for p in matches if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < 20:
        return None, {"align": "few-matches", "matches": len(good)}
    return (np.float32([ka[m.queryIdx].pt for m in good]), np.float32([kg[m.trainIdx].pt for m in good])), {}


def fit_similarity(pa: np.ndarray, pg: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """대응점 pa -> pg 로 가는 이동·회전·균등 배율 행렬(2x3), RANSAC."""
    A, inliers = cv2.estimateAffinePartial2D(pa, pg, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if A is None:
        return None, {"align": "ransac-failed"}
    n_in = int(inliers.sum())
    scale = float(np.hypot(A[0, 0], A[1, 0]))
    angle = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    info = {"align_inliers": n_in, "align_scale": round(scale, 3), "align_angle": round(angle, 2)}
    if n_in < 25 or n_in / len(pa) < 0.25 or not (0.7 < scale < 1.45) or abs(angle) > 3:
        return None, {**info, "align": "rejected"}
    return A, {**info, "align": "ok"}


def fit_affine(pa: np.ndarray, pg: np.ndarray) -> np.ndarray | None:
    """대응점 pa -> pg 로 가는 일반 아핀 행렬(가로·세로 배율이 달라도 됨). 믿을 만하지 않으면 None."""
    F, inliers = cv2.estimateAffine2D(pa, pg, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if F is None:
        return None
    n_in = int(inliers.sum())
    sx, sy = float(np.hypot(F[0, 0], F[1, 0])), float(np.hypot(F[0, 1], F[1, 1]))
    shear = float(F[:, 0] @ F[:, 1]) / (sx * sy)
    if n_in < 25 or n_in / len(pa) < 0.25 or not (0.7 < sx < 1.45 and 0.7 < sy < 1.45) \
            or abs(sx / sy - 1) > 0.1 or abs(shear) > 0.05:
        return None
    return F


def sift_similarity(a: np.ndarray, g: np.ndarray) -> tuple[np.ndarray | None, dict]:
    """회색조 이미지 a -> g 로 가는 이동·회전·균등 배율 행렬(2x3)을 SIFT + RANSAC으로 추정한다."""
    pts, info = sift_matches(a, g)
    return (None, info) if pts is None else fit_similarity(*pts)


def estimate_matrix(generated: Image.Image, src: Image.Image, layout: Layout
                    ) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    """편집 모델은 원본을 조금 옮기거나 키워서 그리기도 한다. 생성 결과 안에서 원본이 실제로 그려진
    위치를 SIFT 특징점 + RANSAC으로 찾아 원본 -> 최종 캔버스 행렬 둘을 돌려준다.

    M: 이동·회전·균등 배율. 원본을 붙일 자리를 정하는 데 쓴다 (원본 비율은 바꾸지 않는다).
    F: 일반 아핀. 모델이 원본을 가로·세로 다른 비율로 그린 모양 그대로 (예: 세로로 2% 늘림).
       M만 쓰면 가운데는 맞아도 위아래 경계가 어긋나 원본 내용이 경계 밖에 한 번 더 보인다."""
    gw, gh = generated.size
    # 생성 해상도에서 원본이 차지할 크기로 맞춰 특징점을 찾는다
    l, t, r, b = layout.box
    k = (r - l) * gw / layout.width / src.width
    small = src.convert("L").resize((max(1, round(src.width * k)), max(1, round(src.height * k))), Image.LANCZOS)
    pts, info = sift_matches(np.asarray(small), np.asarray(generated.convert("L")))
    if pts is None:
        return None, None, info
    A, info = fit_similarity(*pts)
    if A is None:
        return None, None, info
    F = fit_affine(*pts)

    # 원본 픽셀 -> 축소 원본(k) -> 생성 해상도(A, F) -> 최종 해상도
    to_small = np.array([[k, 0, 0], [0, k, 0], [0, 0, 1]])
    to_final = np.array([[layout.width / gw, 0, 0], [0, layout.height / gh, 0], [0, 0, 1]])
    M = (to_final @ _h(A) @ to_small)[:2]
    F = M if F is None else (to_final @ _h(F) @ to_small)[:2]
    shift = M[:, 2] - planned_matrix(src, layout)[:, 2]
    return M, F, {**info, "align": "ok", "align_shift_px": [round(float(s)) for s in shift]}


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


def _corners(P: np.ndarray, src_size: tuple[int, int]) -> np.ndarray:
    sw, sh = src_size
    return _h(P) @ np.array([[0, sw, 0, sw], [0, 0, sh, sh], [1, 1, 1, 1]], dtype=np.float64)


def edge_fill(base: np.ndarray, box: tuple[float, float, float, float], width: int, height: int,
              margin: float, max_rate: float = 0.45) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict]:
    """원본을 계획한 자리에 두려고 모델 출력을 옮기면(base: 최종 좌표 -> 모델 출력 좌표), 화면 가장자리에
    모델 출력 밖을 가리키는 띠가 생긴다. 원본에서 먼 쪽 배경을 늘려 그 띠를 채우는 보정을 만든다.

    변마다 가장자리에서 원본 쪽으로 가며 줄어드는 2차 곡선만큼 표본 위치를 안쪽으로 당긴다. 그래서 화면 끝
    (보통 하늘·천장·바닥)이 가장 많이 늘고 원본 바로 옆은 그대로다. 원본이 화면 좌우 끝까지 차 있으면
    좌우 보정은 원본 위아래의 생성 영역에만 준다.
    돌려주는 값: (x 보정, y 보정) 모델 좌표 오프셋 배열, 또는 화면 끝을 max_rate보다 많이 늘려야 하면 None."""
    l, t, r, b = box
    W, H = width, height
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    qx = base[0, 0] * xs + base[0, 1] * ys + base[0, 2]
    qy = base[1, 0] * xs + base[1, 1] * ys + base[1, 2]
    fx, fy = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    # 원본 위아래 생성 영역에서 1, 원본 높이 안에서 0 (좌우 보정이 원본 경계의 블렌딩 띠를 흔들지 않게)
    outside = np.clip(np.maximum(t - ys, ys - b), 0, None) / max(margin, 1)
    vfade = np.clip(outside, 0, 1) ** 2 * (3 - 2 * np.clip(outside, 0, 1))
    deficits = {"top": max(0.0, -float(qy[0].min())), "bottom": max(0.0, float(qy[-1].max()) - (H - 1)),
                "left": max(0.0, -float(qx[:, 0].min())), "right": max(0.0, float(qx[:, -1].max()) - (W - 1))}
    for side, d in deficits.items():
        if d < 0.5:
            continue
        if side == "top":
            span, k, fade = t - margin, 1 - ys / max(t - margin, 1), 1
        elif side == "bottom":
            span, k, fade = H - 1 - (b + margin), (ys - (b + margin)) / max(H - 1 - (b + margin), 1), 1
        elif side == "left":
            touches = l <= margin
            span = W / 4 if touches else l - margin
            k, fade = 1 - xs / max(span, 1), vfade if touches else 1
        else:
            touches = r >= W - margin
            span = W / 4 if touches else W - 1 - (r + margin)
            k, fade = (xs - (W - 1 - span)) / max(span, 1), vfade if touches else 1
        if span <= 0 or 2 * d / span > max_rate:
            return None, {"fill": f"too-much-{side}", "fill_px": round(d)}
        k = np.clip(k, 0, None)
        shift = d * k * k * fade
        if side == "top":
            fy += shift
        elif side == "bottom":
            fy -= shift
        elif side == "left":
            fx += shift
        else:
            fx -= shift
    filled = {s: round(d) for s, d in deficits.items() if d >= 0.5}
    return (fx, fy), ({"fill_px": filled} if filled else {})


def warp_generated(full: np.ndarray, M: np.ndarray, F: np.ndarray, P: np.ndarray, src_size: tuple[int, int],
                   reach: float, fill: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[np.ndarray, float]:
    """모델 출력(최종 해상도)을 원본이 P 자리에 붙는 최종 좌표로 옮긴다.

    M(균등 배율)만큼 옮기는 것이 기본이다. 모델이 원본을 F 모양(가로·세로 비율이 다름)으로 그렸으면,
    원본 근처는 F 대응을 따라 경계가 정확히 맞게 하고, 원본에서 reach 픽셀까지 멀어지며 기본 이동으로
    돌아간다. fill(edge_fill)이 있으면 화면 가장자리의 빈 띠를 바깥 배경을 늘려 채운다.
    생성 영역만 살짝 늘거나 줄고, 원본 픽셀은 그대로다.
    돌려주는 값: 옮긴 이미지, 원본 모서리에서 F와 M이 어긋나던 최대 거리(px)."""
    H, W = full.shape[:2]
    sw, sh = src_size
    P_inv = np.linalg.inv(_h(P))
    base, exact = (_h(M) @ P_inv)[:2], (_h(F) @ P_inv)[:2]  # 최종 좌표 -> 모델 출력 좌표
    gap = float(np.linalg.norm((exact - base) @ _corners(P, src_size), axis=0).max())
    if gap < 1 and fill is None:
        if P is M:
            return full, gap
        T = _h(P) @ np.linalg.inv(_h(M))
        return cv2.warpAffine(full, T[:2], (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE), gap

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    mx = base[0, 0] * xs + base[0, 1] * ys + base[0, 2]
    my = base[1, 0] * xs + base[1, 1] * ys + base[1, 2]
    if gap >= 1:
        hard = cv2.warpAffine(np.full((sh, sw), 255, np.uint8), P, (W, H), flags=cv2.INTER_NEAREST)
        dist = cv2.distanceTransform((hard == 0).astype(np.uint8), cv2.DIST_L2, 5)
        t = np.clip(dist / reach, 0, 1)
        w = 1 - t * t * (3 - 2 * t)  # 원본 안과 경계 = 1, reach 밖 = 0 (smoothstep)
        d = exact - base
        mx += w * (d[0, 0] * xs + d[0, 1] * ys + d[0, 2])
        my += w * (d[1, 0] * xs + d[1, 1] * ys + d[1, 2])
    if fill is not None:
        mx += fill[0]
        my += fill[1]
    out = cv2.remap(full, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LANCZOS4,
                    borderMode=cv2.BORDER_REPLICATE)
    return out, gap


def composite(generated: Image.Image, src: Image.Image, layout: Layout, feather: int = 24,
              align: bool = True, color_match: bool = True) -> tuple[Image.Image, dict]:
    """생성 결과를 최종 해상도로 올리고, 원본 영역은 원본 픽셀로 되돌린다.

    align=True면 모델이 원본을 그린 위치·배율을 찾아 둘을 맞춘다. 원본은 늘 계획한 자리에 둔다
    (모델이 원본을 위로 옮겨 그려도 얼굴 높이가 모델마다 같게).
      - 모델 출력을 움직여 원본을 계획한 자리에 두고, 그래도 화면을 다 덮으면 그대로 쓴다 (모델이 원본을
        작게 그려 옆에 원본에 없던 띠를 만든 경우, 그 띠는 화면 밖으로 밀려난다).
      - 옮긴 모델 출력이 화면 가장자리를 비우면, 원본에서 먼 바깥 배경을 늘려 채운다 (edge_fill).
      - 그러려면 너무 많이 늘려야 할 때만 모델이 그린 자리에 원본을 붙인다.
      - 모델이 원본을 가로·세로 다른 비율로 그렸으면 경계 근처의 생성 영역을 그 모양에 맞춘다 (warp_generated).
    color_match=True면 생성 영역의 색을 원본에 맞춘다 (원본 픽셀은 그대로)."""
    W, H = layout.width, layout.height
    full = np.asarray(generated.convert("RGB").resize((W, H), Image.LANCZOS))
    M_plan = planned_matrix(src, layout)
    M, F, info = estimate_matrix(generated, src, layout) if align else (None, None, {"align": "off"})
    if M is None:
        M = M_plan
    else:
        # 모델 출력 좌표 -> 계획 좌표. 이렇게 옮긴 모델 출력이 화면을 다 덮으면 계획한 배치를 쓴다
        T = _h(M_plan) @ np.linalg.inv(_h(M))
        fill, placement = None, "planned"
        if _covers(T, W, H, tol=4):
            P = M_plan
        else:
            c = _corners(M_plan, src.size)
            box = (c[0].min(), c[1].min(), c[0].max(), c[1].max())
            fill, fill_info = edge_fill((_h(M) @ np.linalg.inv(_h(M_plan)))[:2], box, W, H, margin=feather)
            info = {**info, **fill_info}
            P, placement = (M_plan, "planned+fill") if fill is not None else (M, "model")
        full, gap = warp_generated(full, M, F, P, src.size, reach=W / 2, fill=fill)
        info = {**info, "placement": placement, "affine_gap_px": round(gap, 1)}
        M = P
    orig = cv2.warpAffine(np.asarray(src.convert("RGB")), M, (W, H), flags=cv2.INTER_LANCZOS4,
                          borderMode=cv2.BORDER_REPLICATE)
    m = warped_mask(M, src, W, H, feather)
    if color_match:
        # 정렬 오차가 섞이지 않게 원본 영역 안쪽(완전히 원본인 곳)만 비교한다
        full, cm = match_colors(full, orig, m >= 0.999)
        info = {**info, **cm}
    out = orig.astype(np.float32) * m[..., None] + full.astype(np.float32) * (1 - m[..., None])
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8)), info
