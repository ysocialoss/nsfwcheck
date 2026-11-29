"""Module providing base models."""

from pydantic import BaseModel


class ImageUrlsRequest(BaseModel):
    """
    Model representing the request body for the /v1/detect/urls endpoint.

    Attributes:
        urls (list[str]): List of image URLs to be processed.
    """

    urls: list[str]


class CategoryScores(BaseModel):
    """
    Raw probability of each category, as a percentage.

    Attributes:
        nsfw (float): Probability the image is NSFW (nudity or sexual).
        gore (float): Probability the image shows gore or graphic violence.
    """

    nsfw: float
    gore: float


class ImageDetectionResponse(BaseModel):
    """
    Base model representing the response body for image detection.

    Attributes:
        is_nsfw (bool): Whether the image is classified as NSFW.
        confidence_percentage (float): Confidence level of the NSFW classification.
        is_gore (bool): Whether the image is classified as gore.
        gore_confidence_percentage (float): Confidence level of the gore classification.
        scores (CategoryScores): Raw per-category probabilities.
    """

    is_nsfw: bool
    confidence_percentage: float
    is_gore: bool
    gore_confidence_percentage: float
    scores: CategoryScores


class FileImageDetectionResponse(ImageDetectionResponse):
    """
    Model extending ImageDetectionResponse with a file attribute.

    Attributes:
        file (str): The name of the file that was processed.
    """

    file_name: str


class UrlImageDetectionResponse(ImageDetectionResponse):
    """
    Model extending ImageDetectionResponse with a URL attribute.

    Attributes:
        url (str): The URL of the image that was processed.
    """

    url: str
