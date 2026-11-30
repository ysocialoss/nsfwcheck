"""Image moderation models: NSFW (nudity/sexual) and gore.

- NSFW: Freepik/nsfw_image_detector, an EVA02-base classifier (448 px) with
  four ordered levels: neutral, low, medium, high. The NSFW score is the
  probability of NSFW_LEVEL or worse, as in the model's own package.
- Gore: zero-shot with the SigLIP2 base image tower against prompt embeddings
  computed once by prepare_models.py.

Both run on every image, on CPU.
"""

import io
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModelForImageClassification, SiglipVisionModel

NSFW_THRESHOLD = float(os.environ.get("NSFW_THRESHOLD", "0.5"))
GORE_THRESHOLD = float(os.environ.get("GORE_THRESHOLD", "0.5"))
# Lowest level counted as NSFW: "low" is the strictest (also flags mildly
# suggestive images), "high" the most lenient (only explicit content).
NSFW_LEVELS = ("neutral", "low", "medium", "high")
NSFW_LEVEL = os.environ.get("NSFW_LEVEL", "medium").strip().lower()
# Preprocessing of eva02_base_patch14_448 (timm): squash-resize, CLIP mean/std.
NSFW_SIZE = 448
NSFW_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
NSFW_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


@dataclass(frozen=True)
class Scores:
    """Probabilities in [0, 1] for each category."""

    nsfw: float
    gore: float

    @property
    def is_nsfw(self) -> bool:
        """Whether the NSFW score passes NSFW_THRESHOLD."""
        return self.nsfw >= NSFW_THRESHOLD

    @property
    def is_gore(self) -> bool:
        """Whether the gore score passes GORE_THRESHOLD."""
        return self.gore >= GORE_THRESHOLD


def confidence(probability: float, flagged: bool) -> float:
    """Confidence in the verdict as a percentage, rounded to one decimal."""
    return round((probability if flagged else 1 - probability) * 100, 1)


def load_image(data: bytes) -> Image.Image:
    """Decode upload bytes into an upright RGB image."""
    with Image.open(io.BytesIO(data)) as image:
        # JPEG can decode at reduced size for free; nothing here needs more
        # than 448 px.
        image.draft("RGB", (768, 768))
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


class _Output(torch.nn.Module):
    """Wraps a Hugging Face model so it takes pixels and returns one tensor."""

    def __init__(self, model: torch.nn.Module, field: str):
        super().__init__()
        self.model = model
        self.field = field

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run the model and return the requested output."""
        return getattr(self.model(pixel_values=pixel_values), self.field)


def _optimize(model: torch.nn.Module, field: str, shape: tuple[int, ...]) -> torch.nn.Module:
    """Channels-last layout plus a frozen TorchScript graph, for CPU speed.

    Outputs match eager mode. Falls back to eager mode if tracing fails, so a
    library update can only make inference slower, never break it.
    """
    wrapped = _Output(model.eval().to(memory_format=torch.channels_last), field).eval()
    example = torch.zeros(shape).contiguous(memory_format=torch.channels_last)
    try:
        with torch.no_grad():
            frozen = torch.jit.freeze(torch.jit.trace(wrapped, example, strict=False))
            frozen(example)
        return frozen
    except Exception:  # pylint: disable=broad-exception-caught
        logging.warning("Could not freeze %s; using eager mode", type(model).__name__,
                        exc_info=True)
        return wrapped


def _pixels(image: Image.Image, size: tuple[int, int], resample: Image.Resampling,
            mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """Resize to size (no crop), normalize, and return a 1xCxHxW channels-last batch."""
    array = np.asarray(image.resize(size, resample), dtype=np.float32)
    array = (array / 255.0 - mean) / std
    return torch.from_numpy(array.transpose(2, 0, 1)).unsqueeze(0).contiguous(
        memory_format=torch.channels_last
    )


class Moderator:  # pylint: disable=too-many-instance-attributes,too-few-public-methods
    """Loads both models once and scores images. Safe to call from threads."""

    def __init__(self, root: Path):
        threads = os.environ.get("TORCH_THREADS")
        if threads:
            torch.set_num_threads(int(threads))

        if NSFW_LEVEL not in NSFW_LEVELS[1:]:
            raise ValueError(f"NSFW_LEVEL must be one of {NSFW_LEVELS[1:]}, got {NSFW_LEVEL!r}")
        model = AutoModelForImageClassification.from_pretrained(
            root / "nsfw", dtype=torch.float32
        )
        labels = list(model.config.label_names)
        if labels != list(NSFW_LEVELS):
            raise ValueError(f"Unexpected NSFW model labels {labels}")
        self.nsfw_indices = list(range(labels.index(NSFW_LEVEL), len(labels)))
        self.nsfw_model = _optimize(model, "logits", (1, 3, NSFW_SIZE, NSFW_SIZE))

        preprocess = json.loads((root / "gore" / "preprocessor_config.json").read_text("utf-8"))
        self.gore_size = (preprocess["size"]["width"], preprocess["size"]["height"])
        self.gore_model = _optimize(
            SiglipVisionModel.from_pretrained(root / "gore" / "vision"),
            "pooler_output", (1, 3, self.gore_size[1], self.gore_size[0]),
        )
        self.gore_resample = Image.Resampling(preprocess["resample"])
        self.gore_mean = np.array(preprocess["image_mean"], dtype=np.float32)
        self.gore_std = np.array(preprocess["image_std"], dtype=np.float32)
        prompts = json.loads((root / "gore" / "prompts.json").read_text("utf-8"))
        self.gore_count = prompts["gore_count"]
        self.prompt_embeddings = torch.tensor(prompts["embeddings"]) * prompts["logit_scale"]

        # One image at a time: each forward already uses every CPU thread, so
        # running requests in parallel would only make them all slower.
        self._lock = threading.Lock()

    def _gore_pixels(self, image: Image.Image) -> torch.Tensor:
        return _pixels(image, self.gore_size, self.gore_resample, self.gore_mean, self.gore_std)

    @torch.inference_mode()
    def score(self, image: Image.Image) -> Scores:
        """Score one RGB image."""
        nsfw_input = _pixels(image, (NSFW_SIZE, NSFW_SIZE), Image.Resampling.BICUBIC,
                             NSFW_MEAN, NSFW_STD)
        gore_input = self._gore_pixels(image)
        with self._lock:
            nsfw_logits = self.nsfw_model(nsfw_input)
            embedding = self.gore_model(gore_input)
        nsfw = nsfw_logits.softmax(-1)[0, self.nsfw_indices].sum().item()
        embedding = torch.nn.functional.normalize(embedding, dim=-1)
        prompt_probs = (embedding @ self.prompt_embeddings.T).softmax(-1)[0]
        gore = prompt_probs[: self.gore_count].sum().item()
        return Scores(nsfw=nsfw, gore=gore)
