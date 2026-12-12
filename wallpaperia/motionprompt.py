"""사진을 보고 '3초 동안 실제로 일어날 법한 작은 움직임'을 고른 뒤, 이미지→영상 모델용 프롬프트를 쓴다.

로컬 Qwen3-VL-4B-Instruct(FLUX 3 Image Klein의 텍스트 인코더로 받아 둔 것)를 쓴다.

    uv run python -m wallpaperia.motionprompt /path/to/photo.png
"""

import json
import re
import sys

from PIL import Image

from wallpaperia.download import cached

INSTRUCTION = """You are directing a 3-second "living photo": an image-to-video model will animate this exact photo for \
an iPhone Live Photo wallpaper. The goal is that the photo subtly comes alive, natural and believable, like a real \
moment filmed by a camera locked on a tripod.

Look carefully at the image and answer with JSON only, using these keys:
"subject": one short line describing what is in the photo (who or what, the setting, the lighting, the visual style).
"motions": a list of 2 to 4 small natural movements that would really happen in this scene within 3 seconds, only for \
things that are visible in the image. Prefer the environment and loose \
materials: hair strands moving in a light breeze, fabric rippling, leaves or grass swaying, water rippling, smoke or \
steam drifting, dust in the light, clouds drifting, a very slight rise of the chest with a breath. People stay frozen \
in their exact pose, position, gaze and facial expression: do not animate faces (no blinking, talking, smiling or head \
turning) and do not move hands or arms. Never add new objects or new light sources, never move the camera.
"prompt": one paragraph of 60 to 110 words for the video model, in present tense. Start with "A static, locked-off \
shot of", describe the scene faithfully, say that the people hold perfectly still with the same expression, then \
describe the motions, and end with "The camera does not move." Match the photo's look (film grain, color grade, era)."""


def load():
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    vlm = cached("black-forest-labs/flux-3-image-klein", "flux3") / "text_encoder"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = Qwen3VLForConditionalGeneration.from_pretrained(vlm, dtype=torch.bfloat16).to(device).eval()
    processor = AutoProcessor.from_pretrained(vlm)
    return model, processor


def write_prompt(image: Image.Image, model=None, processor=None) -> dict:
    """{"subject": str, "motions": [str], "prompt": str} (+ "raw" 모델 출력)."""
    import torch

    if model is None:
        model, processor = load()
    # 세로로 긴 배경화면은 그대로 넣으면 토큰이 많아진다: 긴 변 1024로 줄인다
    img = image.convert("RGB")
    s = 1024 / max(img.size)
    if s < 1:
        img = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    messages = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": INSTRUCTION}]}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=500, do_sample=False)
    text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
    m = re.search(r"\{.*\}", text, re.S)
    data = json.loads(m.group(0)) if m else {}
    prompt = data.get("prompt") or text.strip()
    if "camera does not move" not in prompt.lower():
        prompt = prompt.rstrip() + " The camera does not move."
    return {"subject": data.get("subject", ""), "motions": data.get("motions", []), "prompt": prompt, "raw": text}


if __name__ == "__main__":
    model, processor = load()
    for path in sys.argv[1:]:
        r = write_prompt(Image.open(path), model, processor)
        print(json.dumps({"image": path, **{k: v for k, v in r.items() if k != "raw"}}, ensure_ascii=False, indent=2))
