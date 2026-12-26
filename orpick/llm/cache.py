"""On-disk content-addressed cache for LLM responses.

Caching is for reproducibility and cost control, NOT a mock: a miss performs a real API
call. Keys are a SHA-256 over (provider, model, messages, params). Values are stored as
individual JSON files so the cache is inspectable and append-safe across processes.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional


def _repo_data_dir() -> Path:
    # orpick/llm/cache.py -> parents[2] == project root (code/ORPick)
    return Path(__file__).resolve().parents[2] / "data"


class LLMCache:
    def __init__(self, root: Optional[str] = None):
        base = Path(root) if root else _repo_data_dir() / "llm_cache"
        base.mkdir(parents=True, exist_ok=True)
        self.root = base

    @staticmethod
    def key(payload: Dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        p = self._path(key)
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def put(self, key: str, value: Dict[str, Any]) -> None:
        # atomic write to avoid torn files under concurrency
        fd, tmp = tempfile.mkstemp(dir=self.root, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(value, fh, ensure_ascii=False)
            os.replace(tmp, self._path(key))
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
