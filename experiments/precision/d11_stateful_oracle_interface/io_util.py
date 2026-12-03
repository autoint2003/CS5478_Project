"""JSON helpers for D11."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if hasattr(o, "item"):
            try:
                return o.item()
            except Exception:
                pass
        if isinstance(o, Path):
            return str(o).replace("\\", "/")
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
