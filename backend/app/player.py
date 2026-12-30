"""The player's own settings: things about their game the video cannot reliably tell (see app.api.routes).

backhand: "one" or "two" handed, or None until the player says. It is never guessed: a one-handed and a two-handed
backhand are measured differently, and the tracking cannot reliably see whether the second hand is on the racket.
"""

import json
from typing import Literal

from pydantic import BaseModel

from app.config import get_settings

Backhand = Literal["one", "two"]


class Player(BaseModel):
    backhand: Backhand | None = None


def _path():
    return get_settings().data_dir / "player.json"


def load() -> Player:
    path = _path()
    if not path.exists():
        return Player()
    try:
        return Player.model_validate_json(path.read_text())
    except ValueError:
        return Player()


def save(player: Player) -> Player:
    path = _path()
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(player.model_dump()))
    partial.replace(path)
    return player
