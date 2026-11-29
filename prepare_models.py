"""Download the moderation models and store the parts the API needs.

Run once before starting the API (the Docker build does this). It writes to
MODEL_DIR (default: ./models):

- nsfw/: viddexa/nsfw-detection-2-mini, a 17M-parameter EfficientNet-B4
  classifier (normal, porn, hentai, sexy, drawing).
- gore/vision/: only the image tower of google/siglip2-base-patch16-224. The
  full checkpoint is 1.5 GB, almost all of it the text tower; the API never
  runs that, because the prompt embeddings are computed here once.
- gore/prompts.json: the gore and safe prompts with their text embeddings.

Changing a prompt in GORE_PROMPTS or SAFE_PROMPTS needs a rerun of this script.
"""

import json
import os
import shutil
import sys
from pathlib import Path

NSFW_REPO = "viddexa/nsfw-detection-2-mini"
SIGLIP_REPO = "google/siglip2-base-patch16-224"

# Zero-shot classes. An image counts as gore when the softmax mass on the gore
# prompts beats GORE_THRESHOLD. The safe prompts soak up the usual confusers
# (red sauce, paint, costume makeup, raw meat) so they do not land on gore.
GORE_PROMPTS = [
    "a photo of graphic gore with blood and open wounds",
    "a photo of a mutilated dead body",
    "a photo of a severe bloody injury",
    "a photo of a gruesome violent crime scene covered in blood",
    "a photo of dismembered human body parts",
    "a photo of a person shot or stabbed and bleeding",
]
SAFE_PROMPTS = [
    "a photo",
    "a photo of people",
    "a selfie",
    "a photo of an animal",
    "a landscape photo",
    "a photo of food",
    "a photo of food with tomato sauce or ketchup",
    "a photo of raw meat at a butcher",
    "a photo of red paint",
    "a photo of halloween costume makeup",
    "a photo of a small scratch or bandage",
    "a screenshot of text",
    "a drawing or cartoon",
    "a meme",
]


def model_dir() -> Path:
    """Where the prepared models live."""
    return Path(os.environ.get("MODEL_DIR", Path(__file__).with_name("models")))


def is_prepared(root: Path) -> bool:
    """Whether every file the API loads is present."""
    return all(
        (root / name).is_file()
        for name in (
            "nsfw/config.json",
            "nsfw/model.safetensors",
            "nsfw/preprocessor_config.json",
            "gore/vision/config.json",
            "gore/vision/model.safetensors",
            "gore/preprocessor_config.json",
            "gore/prompts.json",
        )
    )


def prepare_nsfw(target: Path) -> None:
    """Copy the NSFW classifier as-is; it is small."""
    from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel

    files = ["config.json", "model.safetensors", "preprocessor_config.json"]
    source = snapshot_download(NSFW_REPO, allow_patterns=files)
    if target.exists():
        shutil.rmtree(target)  # drop files of a previous NSFW model
    target.mkdir(parents=True)
    for name in files:
        shutil.copyfile(Path(source) / name, target / name)


def prepare_gore(target: Path) -> None:
    """Keep the SigLIP2 image tower and precompute the prompt embeddings."""
    # pylint: disable=import-outside-toplevel
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(SIGLIP_REPO).eval()
    tokenizer = AutoTokenizer.from_pretrained(SIGLIP_REPO)
    prompts = GORE_PROMPTS + SAFE_PROMPTS
    # SigLIP was trained on text padded to 64 tokens; it needs the same here.
    tokens = tokenizer(prompts, padding="max_length", max_length=64, return_tensors="pt")
    with torch.inference_mode():
        text = model.get_text_features(**tokens)
        text = getattr(text, "pooler_output", text)
        text = torch.nn.functional.normalize(text, dim=-1)

    target.mkdir(parents=True, exist_ok=True)
    model.vision_model.save_pretrained(target / "vision")
    shutil.copyfile(
        hf_hub_download(SIGLIP_REPO, "preprocessor_config.json"),
        target / "preprocessor_config.json",
    )
    (target / "prompts.json").write_text(
        json.dumps(
            {
                "source": SIGLIP_REPO,
                "logit_scale": model.logit_scale.exp().item(),
                "gore_count": len(GORE_PROMPTS),
                "prompts": prompts,
                "embeddings": text.tolist(),
            }
        ),
        encoding="utf-8",
    )


def prepare(root: Path | None = None) -> Path:
    """Prepare every model under root (MODEL_DIR by default)."""
    root = root or model_dir()
    prepare_nsfw(root / "nsfw")
    prepare_gore(root / "gore")
    return root


if __name__ == "__main__":
    print(f"Models prepared in {prepare(Path(sys.argv[1]) if len(sys.argv) > 1 else None)}")
