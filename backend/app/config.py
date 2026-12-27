from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration. Every field can be overridden with a SWEETSPOT_* environment variable."""

    model_config = SettingsConfigDict(env_prefix="SWEETSPOT_", env_file=".env", extra="ignore")

    data_dir: Path = BACKEND_DIR / "data"
    # SQLite works out of the box for local development; docker-compose points this at PostgreSQL.
    database_url: str = ""
    # MediaPipe's heavy model: about 3x slower than "full" but far more reliable when the arm is folded behind the
    # head at the racket drop (fewer left/right swaps and misplaced elbows).
    pose_model_path: Path = BACKEND_DIR / "models" / "pose_landmarker_heavy.task"
    # The SMPL body model for the realistic 3D body (download it yourself: see app/body/__init__.py). When unset,
    # models/smpl/SMPL_MALE.pkl is used if present, else models/smpl/SMPL_NEUTRAL.pkl.
    smpl_model_path: Path | None = None

    # HMR 2.0, which improves the realistic body from the video's pixels (see app/body/hmr.py): its own Python
    # environment (venv/) and home folder with its weights (home/). Bodies are built without it when it is missing.
    hmr_dir: Path = Path.home() / ".sweetspot" / "hmr"

    max_upload_mb: int = 500
    max_duration_s: float = 120.0
    allowed_extensions: tuple[str, ...] = (".mp4", ".mov")

    # Videos are normalized to H.264 so every browser can play them and the pipeline sees upright frames.
    normalize_max_dimension: int = 1280
    normalize_max_fps: int = 60

    # Pose estimation runs on chunks of the video in this many processes at once. 0 picks one per performance
    # core (half the logical cores, at most 4): more gives no further speed-up on a laptop.
    pose_workers: int = 0

    # Coaching feedback. Credentials: ANTHROPIC_API_KEY (here or in backend/.env), or an `ant auth login` profile.
    feedback_model: str = "claude-opus-5-6"
    anthropic_api_key: str = Field(
        "", validation_alias=AliasChoices("SWEETSPOT_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )

    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    worker_threads: int = 1

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{self.data_dir / 'sweetspot.db'}"


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings
