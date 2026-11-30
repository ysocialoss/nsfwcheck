"""Image moderation through OpenAI's omni-moderation model.

- NSFW: the larger of the `sexual` and `sexual/minors` category scores.
- Gore: the `violence/graphic` category score.

Images are decoded and re-encoded as JPEG (max 1024 px) before sending, so any
format Pillow reads (including the AVIF the API sends) works.
"""

import asyncio
import base64
import io
import logging
import os
from dataclasses import dataclass

import aiohttp
from PIL import Image, ImageOps

NSFW_THRESHOLD = float(os.environ.get("NSFW_THRESHOLD", "0.5"))
GORE_THRESHOLD = float(os.environ.get("GORE_THRESHOLD", "0.5"))
MODEL = os.environ.get("OPENAI_MODERATION_MODEL", "omni-moderation-2024-09-26")
ENDPOINT = os.environ.get("OPENAI_MODERATION_URL", "https://api.openai.com/v1/moderations")
MAX_SIZE = 1024
RETRIES = 2
# The API waits 15 s for a verdict while the uploader waits, so give up well before that.
DEADLINE_SECONDS = float(os.environ.get("OPENAI_MODERATION_DEADLINE", "12"))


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


class UpstreamError(Exception):
    """The moderation API could not give a verdict."""


def confidence(probability: float, flagged: bool) -> float:
    """Confidence in the verdict as a percentage, rounded to one decimal."""
    return round((probability if flagged else 1 - probability) * 100, 1)


def load_image(data: bytes) -> Image.Image:
    """Decode upload bytes into an upright RGB image."""
    with Image.open(io.BytesIO(data)) as image:
        image.draft("RGB", (MAX_SIZE * 2, MAX_SIZE * 2))
        image = ImageOps.exif_transpose(image)
        return image.convert("RGB")


def to_data_url(image: Image.Image) -> str:
    """Downscale and encode an image as a JPEG data URL."""
    image = image.copy()
    image.thumbnail((MAX_SIZE, MAX_SIZE), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


class OpenAIModerator:  # pylint: disable=too-few-public-methods
    """Scores images with the OpenAI moderation endpoint."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required")
        self._headers = {"Authorization": f"Bearer {api_key}"}

    async def _request(self, payload: dict) -> dict:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + DEADLINE_SECONDS
        async with aiohttp.ClientSession() as session:
            for attempt in range(RETRIES + 1):
                timeout = aiohttp.ClientTimeout(total=max(deadline - loop.time(), 0.1))
                try:
                    async with session.post(
                        ENDPOINT, json=payload, headers=self._headers, timeout=timeout
                    ) as response:
                        if response.status == 200:
                            return await response.json()
                        retryable = response.status == 429 or response.status >= 500
                        body = await response.text()
                        logging.warning(
                            "Moderation API returned %d: %s", response.status, body[:300]
                        )
                        if not retryable or attempt == RETRIES:
                            raise UpstreamError(f"HTTP {response.status}")
                        delay = float(response.headers.get("Retry-After", 2 ** attempt))
                except (aiohttp.ClientError, asyncio.TimeoutError) as error:
                    if attempt == RETRIES:
                        raise UpstreamError(str(error)) from error
                    delay = 2 ** attempt
                # Retry only while another attempt still fits before the deadline.
                delay = min(delay, 2)
                if deadline - loop.time() < delay + 1:
                    raise UpstreamError("Moderation deadline reached")
                await asyncio.sleep(delay)
        raise UpstreamError("unreachable")

    async def score(self, image: Image.Image) -> Scores:
        """Score one RGB image."""
        payload = {
            "model": MODEL,
            "input": [{"type": "image_url", "image_url": {"url": to_data_url(image)}}],
        }
        body = await self._request(payload)
        try:
            scores = body["results"][0]["category_scores"]
            nsfw = max(float(scores.get("sexual", 0)), float(scores.get("sexual/minors", 0)))
            gore = float(scores.get("violence/graphic", 0))
        except (KeyError, IndexError, TypeError, ValueError) as error:
            raise UpstreamError("Unexpected moderation response") from error
        return Scores(nsfw=nsfw, gore=gore)
