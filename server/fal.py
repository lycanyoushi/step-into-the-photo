"""Send the photograph, the visitor and a prompt to a generative editor.

Three multi-image editors are supported:
    kontext   fal-ai/flux-pro/kontext/max/multi   (FLUX.1 Kontext [max], multi-image)
    qwen      fal-ai/qwen-image-edit-plus          (Qwen-Image-Edit-2509)
    openai    gpt-image-2 or OPENAI_IMAGE_MODEL    (OpenAI images/edits)

The fal.ai key is read from the FAL_KEY environment variable and the OpenAI key from
OPENAI_API_KEY when a request is made; neither is logged or returned. Images are sent
to the chosen service, so the photos leave this machine. The OpenAI editor ignores the
seed and takes quality from OPENAI_IMAGE_QUALITY (low, medium or high; high unset).
Results are cached under the model cache directory, keyed by a hash of the inputs, so
re-running an evaluation does not pay twice.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time

import numpy as np
import requests
from PIL import Image

from server.weights import CACHE

ENDPOINTS = {
    "kontext": "fal-ai/flux-pro/kontext/max/multi",
    "qwen": "fal-ai/qwen-image-edit-plus",
    "openai": "gpt-image",
}
QUEUE = "https://queue.fal.run/"
OPENAI_URL = "https://api.openai.com/v1/images/edits"
# The sizes the gpt-image editors can return, by aspect ratio.
OPENAI_SIZES = {"1024x1024": 1.0, "1536x1024": 1.5, "1024x1536": 2 / 3}
GENERATIONS = CACHE / "generations"
KONTEXT_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "4:3": 4 / 3, "3:2": 3 / 2, "1:1": 1.0,
                  "2:3": 2 / 3, "3:4": 3 / 4, "9:16": 9 / 16, "9:21": 9 / 21}


def build_prompt(placement: str) -> str:
    where = placement.strip().rstrip(".") or "where a person would naturally stand"
    return (
        "The first image is a photograph. The second image shows the person, or the people, to add. "
        f"Add everyone from the second image into the photograph, {where}. "
        "Keep the camera framing of the photograph identical: do not zoom, crop or widen the view. "
        "Do not move, resize or re-pose anyone already in the photograph; fit the new people around "
        "them at a matching scale, cropped by the frame if need be. "
        "Match the photograph's lighting direction, colour, focus and grain, with a natural shadow. "
        "Do not change anything else in the photograph: keep every person already in it, "
        "their poses, clothing, and the background exactly as they are."
    )


def available() -> bool:
    return bool(os.environ.get("FAL_KEY") or os.environ.get("OPENAI_API_KEY"))


def _data_uri(rgb: np.ndarray, side: int = 1536) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=93)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _png_bytes(rgb: np.ndarray, side: int = 1536) -> bytes:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


def _generate_openai(scene: np.ndarray, visitor: np.ndarray | None, prompt: str, timeout: float):
    h, w = scene.shape[:2]
    model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2")
    size = min(OPENAI_SIZES, key=lambda k: abs(np.log(OPENAI_SIZES[k] / (w / h))))
    quality = os.environ.get("OPENAI_IMAGE_QUALITY", "high")
    parts = [_png_bytes(scene)] + ([] if visitor is None else [_png_bytes(visitor)])
    digest = hashlib.sha256(
        json.dumps({"endpoint": model, "prompt": prompt, "size": size, "quality": quality},
                   sort_keys=True).encode() + b"".join(parts)).hexdigest()[:24]
    cached = GENERATIONS / f"openai-{digest}.png"
    info = {"endpoint": model, "prompt": prompt, "size": size, "quality": quality, "cache": str(cached)}
    if cached.is_file():
        return np.array(Image.open(cached).convert("RGB")), {**info, "cached": True}

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set the OPENAI_API_KEY environment variable (your OpenAI key) before starting the studio.")
    start = time.time()

    def call(extra):
        return requests.post(
            OPENAI_URL,
            headers={"Authorization": f"Bearer {key}"},
            data={"model": model, "prompt": prompt, "size": size, "n": 1,
                  "quality": quality, **extra},
            files=[("image[]", (f"image{i}.png", p, "image/png"))
                   for i, p in enumerate(parts)],
            timeout=timeout)

    # input_fidelity keeps faces closer to the inputs, but not every model takes it.
    r = call({"input_fidelity": "high"})
    if r.status_code == 400 and "input_fidelity" in r.text:
        r = call({})
    if r.status_code >= 400:
        raise RuntimeError(f"OpenAI refused the request ({r.status_code}): {_reason(r)}")
    raw = base64.b64decode(r.json()["data"][0]["b64_json"])
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(cached)
    return rgb, {**info, "cached": False, "seconds": round(time.time() - start, 1)}


def _payload(model: str, scene: np.ndarray, visitor: np.ndarray | None, prompt: str, seed: int) -> dict:
    h, w = scene.shape[:2]
    urls = [_data_uri(scene)] + ([] if visitor is None else [_data_uri(visitor)])
    body = {"prompt": prompt, "image_urls": urls,
            "num_images": 1, "output_format": "png", "seed": seed}
    if model == "kontext":
        body["aspect_ratio"] = min(KONTEXT_RATIOS, key=lambda k: abs(np.log(KONTEXT_RATIOS[k] / (w / h))))
        body["guidance_scale"] = 3.5
    else:
        k = min(1.0, 1536 / max(w, h))
        body["image_size"] = {"width": int(round(w * k / 16) * 16), "height": int(round(h * k / 16) * 16)}
        body["num_inference_steps"] = 50
        body["guidance_scale"] = 4
    return body


def generate(scene: np.ndarray, visitor: np.ndarray | None, placement: str, model: str = "kontext",
             seed: int = 7, timeout: float = 240.0, prompt: str | None = None):
    """Return (generated RGB array, info). Raises RuntimeError with a readable message.

    With visitor=None only the scene is sent — a whole-scene edit (a relight, a
    background swap); pass the full instruction as `prompt`."""
    if model not in ENDPOINTS:
        raise ValueError(f"Unknown model {model!r}; use one of {', '.join(ENDPOINTS)}.")
    prompt = prompt or build_prompt(placement)
    if model == "openai":
        return _generate_openai(scene, visitor, prompt, timeout)
    body = _payload(model, scene, visitor, prompt, seed)
    digest = hashlib.sha256(json.dumps({"endpoint": ENDPOINTS[model], **body}, sort_keys=True).encode()).hexdigest()[:24]
    cached = GENERATIONS / f"{model}-{digest}.png"
    info = {"endpoint": ENDPOINTS[model], "prompt": prompt, "seed": seed, "cache": str(cached)}
    if cached.is_file():
        return np.array(Image.open(cached).convert("RGB")), {**info, "cached": True}

    key = os.environ.get("FAL_KEY")
    if not key:
        raise RuntimeError("Set the FAL_KEY environment variable (your fal.ai API key) before starting the studio.")
    headers = {"Authorization": f"Key {key}", "Content-Type": "application/json"}
    start = time.time()
    r = requests.post(QUEUE + ENDPOINTS[model], headers=headers, json=body, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"fal.ai refused the request ({r.status_code}): {_reason(r)}")
    job = r.json()
    status_url, response_url = job["status_url"], job["response_url"]
    while True:
        if time.time() - start > timeout:
            requests.put(job.get("cancel_url", status_url.replace("/status", "/cancel")), headers=headers, timeout=20)
            raise RuntimeError(f"fal.ai did not finish within {timeout:.0f} s.")
        time.sleep(1.5)
        s = requests.get(status_url, headers=headers, timeout=30)
        if s.status_code >= 400:
            raise RuntimeError(f"fal.ai status failed ({s.status_code}): {_reason(s)}")
        state = s.json()
        if state.get("status") == "COMPLETED":
            if state.get("error"):
                raise RuntimeError(f"fal.ai generation failed: {state['error']}")
            break
    res = requests.get(response_url, headers=headers, timeout=60)
    if res.status_code >= 400:
        raise RuntimeError(f"fal.ai result failed ({res.status_code}): {_reason(res)}")
    out = res.json()
    if any(out.get("has_nsfw_concepts") or []):
        raise RuntimeError("fal.ai's safety filter blocked the result.")
    url = out["images"][0]["url"]
    if url.startswith("data:"):
        raw = base64.b64decode(url.split(",", 1)[1])
    else:
        img = requests.get(url, timeout=120)
        img.raise_for_status()
        raw = img.content
    rgb = np.array(Image.open(io.BytesIO(raw)).convert("RGB"))
    GENERATIONS.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(cached)
    return rgb, {**info, "cached": False, "seconds": round(time.time() - start, 1), "seed": out.get("seed", seed)}


def _reason(response) -> str:
    try:
        j = response.json()
        detail = j.get("detail") or j.get("error") or j
        return json.dumps(detail)[:400] if not isinstance(detail, str) else detail[:400]
    except ValueError:
        return response.text[:400]
