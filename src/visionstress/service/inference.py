"""Bounded, serializable inference settings shared by registry and runner."""

from pydantic import BaseModel, Field, model_validator


class InferenceSettings(BaseModel):
    image_size: int = Field(default=640, ge=320, le=1280)
    confidence: float = Field(default=0.001, ge=0.0001, le=1)
    nms_iou: float = Field(default=0.7, ge=0.05, le=1)
    max_detections: int = Field(default=300, ge=1, le=1000)

    @model_validator(mode="after")
    def aligned_size(self):
        if self.image_size % 32:
            raise ValueError("image_size must be divisible by 32")
        if self.confidence > 0.25:
            raise ValueError("confidence must not exceed the evaluator's 0.25 counting threshold")
        return self


DEFAULT_INFERENCE = InferenceSettings().model_dump()


def validated_inference(value: dict | None) -> dict:
    return InferenceSettings.model_validate(value or DEFAULT_INFERENCE).model_dump()
