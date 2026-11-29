"""Module providing an API for NSFW and gore image detection."""

import logging
from pathlib import Path
import aiohttp
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from PIL import UnidentifiedImageError
import torch
from models import (
    FileImageDetectionResponse,
    UrlImageDetectionResponse,
    ImageUrlsRequest,
)
from moderation import Moderator, confidence, load_image
from prepare_models import is_prepared, model_dir, prepare


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["null"],  # Standalone HTML opened from the filesystem.
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


@app.get("/", include_in_schema=False)
async def upload_page():
    """Serve the local image checker."""
    return FileResponse(Path(__file__).with_name("check.html"))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

# The Docker image ships prepared models; a local checkout downloads them once.
MODEL_ROOT = model_dir()
if not is_prepared(MODEL_ROOT):
    logging.info("Preparing models in %s (first run only)", MODEL_ROOT)
    prepare(MODEL_ROOT)
moderator = Moderator(MODEL_ROOT)

logging.info("PyTorch version: %s, %d threads", torch.__version__, torch.get_num_threads())


async def download_image(image_url: str) -> bytes:
    """Download an image from a URL."""
    async with aiohttp.ClientSession() as session:
        async with session.get(image_url) as response:
            if response.status != 200:
                raise HTTPException(
                    status_code=response.status, detail="Image could not be retrieved."
                )
            return await response.read()


def analyze(image_data: bytes) -> dict:
    """Decode and score an image; runs in a worker thread."""
    try:
        image = load_image(image_data)
    except (UnidentifiedImageError, OSError, ValueError) as e:
        raise HTTPException(status_code=400, detail="The file is not a readable image.") from e
    scores = moderator.score(image)
    return {
        "is_nsfw": scores.is_nsfw,
        "confidence_percentage": confidence(scores.nsfw, scores.is_nsfw),
        "is_gore": scores.is_gore,
        "gore_confidence_percentage": confidence(scores.gore, scores.is_gore),
        "scores": {
            "nsfw": round(scores.nsfw * 100, 1),
            "gore": round(scores.gore * 100, 1),
        },
    }


@app.post("/v1/detect", response_model=FileImageDetectionResponse)
async def classify_image(file: UploadFile = File(None)):
    """Function analyzing image."""
    if file is None:
        raise HTTPException(
            status_code=400,
            detail="An image file must be provided.",
        )

    logging.info("Processing %s", file.filename)
    result = await run_in_threadpool(analyze, await file.read())
    return FileImageDetectionResponse(**result, file_name=file.filename)


@app.post("/v1/detect/urls", response_model=list[UrlImageDetectionResponse])
async def classify_images(request: ImageUrlsRequest):
    """Function analyzing images from URLs."""
    response_data = []
    for image_url in request.urls:
        logging.info("Downloading image from URL: %s", image_url)
        image_data = await download_image(image_url)
        result = await run_in_threadpool(analyze, image_data)
        response_data.append(UrlImageDetectionResponse(**result, url=image_url))
    return response_data


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
