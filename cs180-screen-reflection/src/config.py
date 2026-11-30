"""Load and validate config.yaml into a convenient object."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Project root = parent of this file's directory (src/..).
ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.yaml"


@dataclass
class AppSpec:
    label: str
    match: list[str]


@dataclass
class Config:
    raw: dict[str, Any]
    apps: list[AppSpec] = field(default_factory=list)

    # --- convenience accessors -------------------------------------------
    @property
    def labels(self) -> list[str]:
        return [a.label for a in self.apps]

    def label_to_index(self) -> dict[str, int]:
        return {lab: i for i, lab in enumerate(self.labels)}

    def get(self, *keys: str, default: Any = None) -> Any:
        node: Any = self.raw
        for k in keys:
            if not isinstance(node, dict) or k not in node:
                return default
            node = node[k]
        return node

    # --- resolved paths (absolute) ---------------------------------------
    def path(self, *keys: str) -> Path:
        rel = self.get("paths", *keys)
        if rel is None:
            raise KeyError(f"paths.{'.'.join(keys)} not in config")
        return ROOT / rel

    @property
    def frames_dir(self) -> Path:
        return ROOT / self.get("paths", "data_dir") / self.get("paths", "frames_subdir")

    @property
    def screens_dir(self) -> Path:
        return ROOT / self.get("paths", "data_dir") / self.get("paths", "screens_subdir")

    @property
    def references_dir(self) -> Path:
        sub = self.get("paths", "references_subdir", default="references")
        return ROOT / self.get("paths", "data_dir") / sub

    @property
    def models_dir(self) -> Path:
        return self.path("models_dir")

    @property
    def figures_dir(self) -> Path:
        return self.path("figures_dir")

    def ensure_dirs(self) -> None:
        for lab in self.labels:
            (self.frames_dir / lab).mkdir(parents=True, exist_ok=True)
            (self.screens_dir / lab).mkdir(parents=True, exist_ok=True)
            (self.references_dir / lab).mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.figures_dir.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike | None = None) -> Config:
    p = Path(path) if path else CONFIG_PATH
    with open(p, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    apps = [AppSpec(label=a["label"], match=list(a["match"])) for a in raw.get("apps", [])]
    if not apps:
        raise ValueError("config.yaml has no `apps` — add at least 2.")
    labels = [a.label for a in apps]
    if len(set(labels)) != len(labels):
        raise ValueError(f"Duplicate app labels in config: {labels}")
    return Config(raw=raw, apps=apps)


if __name__ == "__main__":
    cfg = load_config()
    print("Project root:", ROOT)
    print("Apps:", cfg.labels)
    print("Frames dir:", cfg.frames_dir)
    print("Screens dir:", cfg.screens_dir)
    print("face_size:", cfg.get("preprocess", "face_size"))
    print("screen_thumb:", cfg.get("capture", "screen_thumb"))
