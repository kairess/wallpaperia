"""모델별 로딩과 생성. 모두 '초록 영역을 채워라' 형태의 편집으로 아웃페인팅한다."""

import gc
import math

import torch
from PIL import Image

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
DTYPE = torch.bfloat16

EDIT_PROMPT = (
    "Outpaint this image. The solid bright green (#00FF00) areas are empty canvas: fill them by naturally "
    "extending the existing picture beyond its borders. Continue the scene, background, bodies, clothing and "
    "objects with matching perspective, lighting, color grading and film grain, so the result looks like one "
    "seamless taller original photograph. Keep the existing picture unchanged. No green, no borders, no frames, "
    "no text."
)


def _generator(seed: int) -> torch.Generator:
    return torch.Generator("cpu").manual_seed(seed)


class Backend:
    name: str
    multiple: int = 32
    max_mp: float | None = None

    def load(self) -> None: ...

    def generate(self, canvas: Image.Image, prompt_extra: str, seed: int, steps: int | None) -> tuple[Image.Image, dict]:
        raise NotImplementedError

    def unload(self) -> None:
        self.pipe = None
        gc.collect()
        if DEVICE == "mps":
            torch.mps.empty_cache()


class Flux2LoraBackend(Backend):
    """FLUX.2 [klein] base 4B + fal/flux-2-klein-4B-outpaint-lora (Apache 2.0)."""

    name = "flux2-lora"
    max_mp = 1.0  # 파이프라인이 참조 이미지를 1MP로 줄이므로 출력도 1MP 이하로 맞춘다
    lora_scale = 1.1  # fal 예제 값
    prompt = "Fill the green spaces according to the image"

    def load(self) -> None:
        from diffusers import Flux2KleinPipeline

        self.pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-4B", torch_dtype=DTYPE)
        self.pipe.load_lora_weights(
            "fal/flux-2-klein-4B-outpaint-lora", weight_name="flux-outpaint-lora.safetensors", adapter_name="outpaint"
        )
        self.pipe.set_adapters(["outpaint"], adapter_weights=[self.lora_scale])
        self.pipe.to(DEVICE)

    def generate(self, canvas, prompt_extra, seed, steps):
        prompt = self.prompt + (f". {prompt_extra}" if prompt_extra else "")
        image = self.pipe(
            image=canvas,
            prompt=prompt,
            width=canvas.width,
            height=canvas.height,
            num_inference_steps=steps or 28,  # fal base/edit/lora 엔드포인트 기본값
            guidance_scale=5.0,
            generator=_generator(seed),
        ).images[0]
        return image, {"prompt": prompt}


class Flux3Backend(Backend):
    """FLUX 3 Image Klein (distilled 16 steps) + 필수 프롬프트 업샘플러."""

    name = "flux3"
    multiple = 32
    max_mp = 4.0

    def load(self) -> None:
        from diffusers import ModularPipeline

        self.pipe = ModularPipeline.from_pretrained("black-forest-labs/flux-3-image-klein")
        self.pipe.load_components(dtype={"vae": torch.float32, "default": DTYPE})
        self.pipe.to(DEVICE)

    def generate(self, canvas, prompt_extra, seed, steps):
        prompt = EDIT_PROMPT + (f" Scene: {prompt_extra}" if prompt_extra else "")
        return self.edit(canvas, prompt, seed, steps)

    def edit(self, image, prompt, seed, steps=None):
        """일반 편집 지시. 참조 이미지 한 장은 4MP까지 원래 크기 그대로 쓰고, 출력도 같은 크기.
        (크기를 넘기지 않으면 파이프라인이 16의 배수로 패딩해 생성한 뒤 원래 크기로 잘라 준다)"""
        kwargs = dict(prompt=prompt, image=image, generator=_generator(seed))
        if steps:
            kwargs["num_inference_steps"] = steps
        out = self.pipe(**kwargs, output=["images", "prompt"])
        upsampled = out["prompt"]
        if isinstance(upsampled, list):
            upsampled = upsampled[0]
        return out["images"][0], {"prompt": prompt, "upsampled_prompt": upsampled}


class Qwen21Backend(Backend):
    """Qwen-Image 2.1 (편집은 같은 체크포인트에 image= 로 조건을 준다)."""

    name = "qwen21"
    multiple = 32
    max_mp = 4.2  # 네이티브 2K

    def load(self) -> None:
        from diffusers import QwenImage21Pipeline

        self.pipe = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1", torch_dtype=DTYPE)
        self.pipe.to(DEVICE)

    def generate(self, canvas, prompt_extra, seed, steps):
        prompt = EDIT_PROMPT + (f" Scene: {prompt_extra}" if prompt_extra else "")
        return self.edit(canvas, prompt, seed, steps)

    def edit(self, image, prompt, seed, steps=None):
        w, h = image.width // self.multiple * self.multiple, image.height // self.multiple * self.multiple
        out = self.pipe(
            prompt=prompt,
            image=image,
            width=w,
            height=h,
            # 조건 이미지도 출력과 같은 면적으로 리사이즈되도록 맞춘다
            output_resolution=round(math.sqrt(w * h)),
            num_inference_steps=steps or 40,
            generator=_generator(seed),
        ).images[0]
        return out.convert("RGB"), {"prompt": prompt}


BACKENDS: dict[str, type[Backend]] = {b.name: b for b in (Flux2LoraBackend, Flux3Backend, Qwen21Backend)}
