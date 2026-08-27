"""Request/response models."""

from typing import List, Optional

from pydantic import BaseModel, Field, field_validator

from .knn import DEFAULT_K, DEFAULT_THRESHOLD
from .landmarks import LANDMARK_COUNT

Landmark = List[float]


class PredefinedGesture(BaseModel):
    id: int
    name: str
    label: str
    description: str


class CustomGestureCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = ""

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        stripped = value.strip()

        if not stripped:
            raise ValueError("name must not be blank")

        return stripped


class CustomGestureUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=64)
    description: Optional[str] = None

    @field_validator("name")
    @classmethod
    def strip_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None

        stripped = value.strip()

        if not stripped:
            raise ValueError("name must not be blank")

        return stripped


class CustomGesture(BaseModel):
    id: int
    name: str
    description: str
    sample_count: int
    created_at: str
    updated_at: str


class SamplesPayload(BaseModel):
    samples: List[List[Landmark]]

    @field_validator("samples")
    @classmethod
    def check_shape(cls, value):
        if not value:
            raise ValueError("at least one sample is required")

        for sample in value:
            if len(sample) != LANDMARK_COUNT:
                raise ValueError("each sample needs exactly %d landmarks" % LANDMARK_COUNT)

            for point in sample:
                if len(point) != 3:
                    raise ValueError("each landmark needs exactly x, y and z")

        return value


class RecognizeRequest(BaseModel):
    landmarks: List[Landmark]
    k: int = Field(default=DEFAULT_K, ge=1, le=50)
    threshold: float = Field(default=DEFAULT_THRESHOLD, gt=0, le=5)
