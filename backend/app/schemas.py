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


class AnalysisOut(AnalysisSummary):
    result: dict[str, Any] | None = None


class ReanalyzeRequest(BaseModel):
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)

    @model_validator(mode="after")
    def check_order(self):
        if self.end_s - self.start_s < 0.5:
            raise ValueError("The selected segment must be at least 0.5 seconds long.")
        return self
