"""File-based model registry: versioned artifacts, active pointer, history, backup/restore, rollback.

Layout under <home>/registry:
  registry.json                 state: active version, version metadata, activation history, events
  versions/vN/model.joblib      immutable model artifact (never deleted)
  versions/vN/metadata.json     copy of the metadata for that version
  versions/vN/profile.json      training-time feature distribution (for drift)
  backups/registry-<ts>.json    state snapshots taken before promotion / rollback
"""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib

from .errors import ConflictError, NotFoundError
from .io import read_json, write_json

STATUSES = ("candidate", "approved", "rejected", "active", "archived")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ModelRegistry:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.versions_dir = self.root / "versions"
        self.backups_dir = self.root / "backups"
        self.state_path = self.root / "registry.json"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._cache: dict[str, object] = {}

    # ---- state ----
    def _read(self) -> dict:
        return read_json(self.state_path, {"active": None, "versions": {}, "activation_history": [], "events": []})

    def _write(self, state: dict) -> None:
        write_json(self.state_path, state)

    @staticmethod
    def _event(state: dict, kind: str, version: str | None, detail: str = "", actor: str = "system") -> None:
        state["events"].append({"at": _now(), "type": kind, "version": version, "detail": detail, "actor": actor})

    # ---- reads ----
    @property
    def active_version(self) -> str | None:
        return self._read()["active"]

    def is_empty(self) -> bool:
        return not self._read()["versions"]

    def get(self, version: str) -> dict:
        v = self._read()["versions"].get(version)
        if v is None:
            raise NotFoundError(f"Model version '{version}' does not exist.")
        return v

    def list_versions(self) -> list[dict]:
        versions = list(self._read()["versions"].values())
        return sorted(versions, key=lambda v: v["number"], reverse=True)

    def history(self) -> dict:
        s = self._read()
        return {"activation_history": s["activation_history"], "events": s["events"][-100:]}

    def candidates(self) -> list[dict]:
        return [v for v in self.list_versions() if v["status"] in ("candidate", "approved", "rejected")]

    def latest_candidate(self) -> dict | None:
        c = self.candidates()
        return c[0] if c else None

    def load_model(self, version: str):
        self.get(version)
        if version not in self._cache:
            path = self.versions_dir / version / "model.joblib"
            if not path.exists():
                raise NotFoundError(f"Artifact for {version} is missing on disk.")
            self._cache[version] = joblib.load(path)
        return self._cache[version]

    def load_profile(self, version: str) -> dict | None:
        return read_json(self.versions_dir / version / "profile.json")

    # ---- writes ----
    def register(self, pipeline, metadata: dict, profile: dict | None = None, status: str = "candidate") -> dict:
        with self._lock:
            state = self._read()
            number = max([v["number"] for v in state["versions"].values()], default=0) + 1
            version = f"v{number}"
            vdir = self.versions_dir / version
            vdir.mkdir(parents=True, exist_ok=False)
            fd, tmp = tempfile.mkstemp(dir=vdir, suffix=".tmp")
            os.close(fd)
            joblib.dump(pipeline, tmp)
            os.replace(tmp, vdir / "model.joblib")
            record = {**metadata, "version": version, "number": number, "status": status, "created_at": _now()}
            write_json(vdir / "metadata.json", record)
            if profile is not None:
                write_json(vdir / "profile.json", profile)
            state["versions"][version] = record
            self._event(state, "registered", version, f"status={status}")
            self._write(state)
            self._cache[version] = pipeline
            return record

    def update(self, version: str, actor: str = "system", event: str | None = None, detail: str = "", **fields) -> dict:
        with self._lock:
            state = self._read()
            if version not in state["versions"]:
                raise NotFoundError(f"Model version '{version}' does not exist.")
            if "status" in fields and fields["status"] not in STATUSES:
                raise ConflictError(f"Invalid status '{fields['status']}'.")
            state["versions"][version].update(fields)
            if event:
                self._event(state, event, version, detail, actor)
            self._write(state)
            write_json(self.versions_dir / version / "metadata.json", state["versions"][version])
            return state["versions"][version]

    def activate(self, version: str, reason: str = "", actor: str = "system") -> dict:
        with self._lock:
            state = self._read()
            if version not in state["versions"]:
                raise NotFoundError(f"Model version '{version}' does not exist.")
            if not (self.versions_dir / version / "model.joblib").exists():
                raise NotFoundError(f"Artifact for {version} is missing on disk.")
            previous = state["active"]
            if previous and previous != version:
                state["versions"][previous]["status"] = "archived"
            state["versions"][version]["status"] = "active"
            state["versions"][version]["activated_at"] = _now()
            state["active"] = version
            state["activation_history"].append({"version": version, "at": _now(), "reason": reason, "actor": actor, "previous": previous})
            self._event(state, "activated", version, reason, actor)
            self._write(state)
            for v in (previous, version):
                if v:
                    write_json(self.versions_dir / v / "metadata.json", state["versions"][v])
            return state["versions"][version]

    def rollback(self, target: str | None = None, reason: str = "", actor: str = "system") -> dict:
        """Re-activate a version that was active before. Default: the one active just before the current."""
        with self._lock:
            state = self._read()
            current = state["active"]
            if current is None:
                raise ConflictError("There is no active model to roll back from.")
            if target is None:
                prior = [h["version"] for h in state["activation_history"] if h["version"] != current]
                if not prior:
                    raise ConflictError("No earlier version is available to roll back to.")
                target = prior[-1]
            if target == current:
                raise ConflictError(f"{target} is already the active version.")
            if target not in state["versions"]:
                raise NotFoundError(f"Model version '{target}' does not exist.")
            if not any(h["version"] == target for h in state["activation_history"]):
                raise ConflictError(f"{target} was never active; promote it through approval instead of rolling back.")
            backup = self.backup_state()
            try:
                result = self.activate(target, reason=f"rollback from {current}: {reason}".strip(": "), actor=actor)
                self.load_model(target)  # verify the artifact loads
            except Exception:
                self.restore_state(backup)
                raise
            return result

    # ---- backup / restore ----
    def backup_state(self) -> Path:
        with self._lock:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            path = self.backups_dir / f"registry-{stamp}.json"
            if self.state_path.exists():
                shutil.copy2(self.state_path, path)
            else:
                write_json(path, self._read())
            return path

    def restore_state(self, backup: Path) -> None:
        with self._lock:
            shutil.copy2(backup, self.state_path)
            state = self._read()
            for v in state["versions"].values():
                write_json(self.versions_dir / v["version"] / "metadata.json", v)
            self._event(state, "restored", state["active"], f"state restored from {Path(backup).name}")
            self._write(state)
