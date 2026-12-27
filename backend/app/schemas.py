from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VideoOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    stroke_type: str
    created_at: datetime
    duration_s: float
    fps: float
    width: int
    height: int
    size_bytes: int


class AnalysisSummary(BaseModel):
    """Lightweight view for lists (dashboard, history)."""

    id: str
    video: VideoOut
    status: str
    stage: str
    progress: float
    error: str | None
    created_at: datetime
    completed_at: datetime | None
    segment: list[float] | None
    serve_count: int | None = None
    suitability: str | None = None
    confidence: str | None = None
    reference_name: str | None = None


class AnalysisOut(AnalysisSummary):
    result: dict[str, Any] | None = None


class ReanalyzeRequest(BaseModel):
    """A segment of the video to analyse; leave both out to analyse the whole video again."""

    start_s: float | None = Field(default=None, ge=0)
    end_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_order(self):
        if (self.start_s is None) != (self.end_s is None):
            raise ValueError("Give both the start and the end of the segment, or neither for the whole video.")
        if self.start_s is not None and self.end_s - self.start_s < 0.5:
            raise ValueError("The selected segment must be at least 0.5 seconds long.")
        return self


class FeedbackOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    analysis_id: str
    status: str
    error: str | None
    created_at: datetime
    content: dict[str, Any] | None


class ReferenceIn(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ReferenceOut(BaseModel):
    id: str
    """Built-in pros have an id starting with "pro-" and no analysis_id; your own references use the analysis id."""
    analysis_id: str | None
    builtin: bool
    source: str | None = None
    name: str
    serve_count: int
    camera_view: str | None
    handedness: str | None
    created_at: datetime | None
    default_serve: int | None = None
    """For a pro with several serves, the one to compare with first (numbered from 1)."""


class ReferenceDetail(ReferenceOut):
    result: dict
