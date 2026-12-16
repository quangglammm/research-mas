"""Atomic JSON checkpoint persistence for research runs."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from research_mas.schemas import RunState, utc_now_iso

_SAFE_RUN_ID_RE = re.compile(r"[^A-Za-z0-9._-]")


class CheckpointStore:
    """Persists and loads RunState snapshots as atomic JSON files."""

    def __init__(self, checkpoints_dir: Path) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def path_for(self, run_id: str) -> Path:
        """Sanitize run_id and return its checkpoint file path."""
        cleaned = _SAFE_RUN_ID_RE.sub("_", run_id.strip()).lstrip(".")
        if not cleaned:
            raise ValueError(f"Invalid run_id: {run_id!r}")
        return self.checkpoints_dir / f"{cleaned}.json"

    def save(self, state: RunState) -> Path:
        """Atomically persist RunState to disk after updating its timestamp."""
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        target_path = self.path_for(state.run_id)
        state.updated_at = utc_now_iso()
        payload = state.model_dump_json(indent=2)

        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.checkpoints_dir,
                prefix=f".{target_path.stem}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                tmp_path = Path(handle.name)
                handle.write(payload)
                handle.flush()
            os.replace(tmp_path, target_path)
        except Exception:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            raise
        return target_path

    def load(self, run_id: str) -> RunState:
        """Load and validate a RunState checkpoint from disk."""
        target_path = self.path_for(run_id)
        if not target_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found for run_id={run_id!r}")
        return RunState.model_validate_json(target_path.read_text(encoding="utf-8"))

    def exists(self, run_id: str) -> bool:
        """Return True if a checkpoint file exists for run_id."""
        return self.path_for(run_id).is_file()

    def list_runs(self) -> list[dict[str, Any]]:
        """Return lightweight run metadata dicts sorted by updated_at descending."""
        if not self.checkpoints_dir.exists():
            return []

        runs: list[dict[str, Any]] = []
        for path in self.checkpoints_dir.glob("*.json"):
            if not path.is_file():
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(data, dict):
                continue

            classification = data.get("classification")
            report = data.get("report")
            mode = (
                (
                    classification.get("mode")
                    if isinstance(classification, dict)
                    else None
                )
                or (report.get("mode") if isinstance(report, dict) else None)
                or data.get("mode_override")
            )
            runs.append(
                {
                    "run_id": data.get("run_id", path.stem),
                    "query": data.get("query", ""),
                    "stage": data.get("stage", "init"),
                    "mode": mode,
                    "updated_at": data.get("updated_at", ""),
                }
            )

        runs.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
        return runs
