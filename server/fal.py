"""Send the photograph, the visitor and a prompt to a generative editor on fal.ai.

Two multi-image editors are supported:
    kontext   fal-ai/flux-pro/kontext/max/multi   (FLUX.1 Kontext [max], multi-image)
    qwen      fal-ai/qwen-image-edit-plus          (Qwen-Image-Edit-2509)

The key is read from the FAL_KEY environment variable when a request is made; it is
never logged or returned. Images are sent inline as base64 data URIs, so the photos
leave this machine for fal.ai. Results are cached under the model cache directory,
keyed by a hash of the inputs, so re-running an evaluation does not pay twice.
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
}
QUEUE = "https://queue.fal.run/"
GENERATIONS = CACHE / "generations"
KONTEXT_RATIOS = {"21:9": 21 / 9, "16:9": 16 / 9, "4:3": 4 / 3, "3:2": 3 / 2, "1:1": 1.0,
                  "2:3": 2 / 3, "3:4": 3 / 4, "9:16": 9 / 16, "9:21": 9 / 21}


def build_prompt(placement: str) -> str:
    where = placement.strip().rstrip(".") or "where a person would naturally stand"
    return (
        "The first image is a photograph. The second image shows one person. "
        f"Add the person from the second image into the photograph, {where}. "
        "Keep the positions of the people in the photograph the same."
        "Match the photograph's lighting direction, colour, focus and grain, with a natural shadow. "
        "Do not change anything else in the photograph: keep every person already in it, "
        "their poses, clothing, and the background exactly as they are."
    )


def available() -> bool:
    return bool(os.environ.get("FAL_KEY"))


def _data_uri(rgb: np.ndarray, side: int = 1536) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((side, side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=93)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _payload(model: str, scene: np.ndarray, visitor: np.ndarray, prompt: str, seed: int) -> dict:
    h, w = scene.shape[:2]
    body = {"prompt": prompt, "image_urls": [_data_uri(scene), _data_uri(visitor)],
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


def generate(scene: np.ndarray, visitor: np.ndarray, placement: str, model: str = "kontext",
             seed: int = 7, timeout: float = 240.0, prompt: str | None = None):
    """Return (generated RGB array, info). Raises RuntimeError with a readable message."""
    if model not in ENDPOINTS:
        raise ValueError(f"Unknown model {model!r}; use one of {', '.join(ENDPOINTS)}.")
    prompt = prompt or build_prompt(placement)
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
