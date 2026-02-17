"""JSON file-backed storage with thread-safe in-memory cache."""
from __future__ import annotations

import json
import os
import threading
from typing import Any, Dict, List, Optional

from .config import DATA_DIR


class JsonStore:
    """Thread-safe JSON file store with in-memory cache and write-through."""

    def __init__(self, filename: str):
        self._path = os.path.join(DATA_DIR, filename)
        self._lock = threading.RLock()
        self._data: Dict[str, dict] = {}
        self._load()

    def _load(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        if os.path.exists(self._path):
            with open(self._path) as f:
                self._data = json.load(f)
        else:
            self._data = {}

    def _flush(self):
        with open(self._path, "w") as f:
            json.dump(self._data, f, indent=2)

    def get(self, key: str) -> Optional[dict]:
        with self._lock:
            return self._data.get(key)

    def get_all(self) -> Dict[str, dict]:
        with self._lock:
            return dict(self._data)

    def put(self, key: str, value: dict):
        with self._lock:
            self._data[key] = value
            self._flush()

    def update(self, key: str, updates: Dict[str, Any]) -> Optional[dict]:
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            item.update(updates)
            self._flush()
            return item

    def count(self) -> int:
        with self._lock:
            return len(self._data)

    def find_by(self, field: str, value: Any) -> List[dict]:
        with self._lock:
            return [v for v in self._data.values() if v.get(field) == value]


# Singleton stores
articles_store = JsonStore("articles.json")
summaries_store = JsonStore("summaries.json")
