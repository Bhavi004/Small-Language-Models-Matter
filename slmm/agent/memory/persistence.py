"""
JSON persistence for memory stores with backup support.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from slmm.constants import BACKUP_ON_SAVE


def ensure_dir(path: Path):
    """Create directory if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def load_store(filepath: Path) -> dict[str, Any]:
    """Load a JSON store from disk. Returns empty dict if missing or corrupt."""
    if not filepath.exists():
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_store(filepath: Path, data: dict[str, Any], backup: bool = BACKUP_ON_SAVE):
    """Save a dict as JSON. Optionally backs up the previous version."""
    ensure_dir(filepath.parent)

    if backup and filepath.exists():
        backup_path = filepath.with_suffix(f".{datetime.now().strftime('%Y%m%d_%H%M%S')}.bak")
        try:
            shutil.copy2(filepath, backup_path)
        except OSError:
            pass  # Best effort backup

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def cleanup_backups(directory: Path, keep: int = 5):
    """Keep only the N most recent backup files per store."""
    for store_name in ("facts", "episodes", "procedures", "relations", "embeddings_cache"):
        backups = sorted(directory.glob(f"{store_name}.*.bak"), reverse=True)
        for old in backups[keep:]:
            try:
                old.unlink()
            except OSError:
                pass
