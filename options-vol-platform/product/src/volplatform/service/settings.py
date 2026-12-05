"""Service configuration, from the environment.

VOLPLATFORM_DATA_DIR        market snapshots (default D:\\options-vol-data)
VOLPLATFORM_STATE_DIR       SQLite state: audit, models, jobs (default <data>/service)
VOLPLATFORM_MODEL_DIR       trained networks (default D:\\options-vol-models)
VOLPLATFORM_API_KEYS        "name:key,name2:key2"; the name becomes the audited actor
VOLPLATFORM_ALLOW_NETWORK   "0" for air-gapped deployments: market-data fetching is refused
VOLPLATFORM_ALLOWED_HOSTS   extra Host headers to accept when no API keys are set
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from volplatform.data.collector import FetchFn, data_root
from volplatform.surrogate.data import model_dir

MIN_KEY_LENGTH = 16


def parse_api_keys(text: str) -> dict[str, str]:
    """'alice:longsecret,desk:other' -> {secret: name}. Rejects short or malformed keys."""
    out: dict[str, str] = {}
    for item in filter(None, (p.strip() for p in text.split(","))):
        name, sep, key = item.partition(":")
        if not sep or not name or len(key) < MIN_KEY_LENGTH:
            raise ValueError(
                f"API keys must look like name:key with a key of >= {MIN_KEY_LENGTH} characters"
            )
        out[key] = name
    return out


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    state_dir: Path
    model_dir: Path
    api_keys: dict[str, str] = field(default_factory=dict, repr=False)
    allow_network: bool = True
    allowed_hosts: tuple[str, ...] = ()
    fetch: FetchFn | None = None  # market-data fetcher; None = Yahoo Finance

    @classmethod
    def from_env(cls) -> Settings:
        data = data_root()
        return cls(
            data_dir=data,
            state_dir=Path(os.environ.get("VOLPLATFORM_STATE_DIR", data / "service")),
            model_dir=model_dir(),
            api_keys=parse_api_keys(os.environ.get("VOLPLATFORM_API_KEYS", "")),
            allow_network=os.environ.get("VOLPLATFORM_ALLOW_NETWORK", "1") != "0",
            allowed_hosts=tuple(
                filter(None, os.environ.get("VOLPLATFORM_ALLOWED_HOSTS", "").split(","))
            ),
        )
