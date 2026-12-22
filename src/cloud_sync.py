"""Zero-cost 24/7 Cloud State Persistence for NAM-PM v2 on Hugging Face Spaces.

Free Hugging Face Spaces reset local ephemeral storage whenever the Space sleeps
or rebuilds. When `HF_TOKEN` and `HF_STATE_REPO` (a free private Hugging Face
Dataset repository) are configured in Space Secrets, this module automatically:
  1. Restores `lake.db`, promoted `M8_NAM_PM_v2_live.pt`, recent `versions/*.pt`,
     and `clips.json` on server startup BEFORE the engine initializes.
  2. Debounces and atomically backs up SQLite (`sqlite3.backup`) + live model
     checkpoints back to the private Dataset repo after new browsing ingestion,
     feedback, bundle imports, or Continual Learning promotions.

When running locally without `HF_TOKEN`/`HF_STATE_REPO`, every method is a
lightweight no-op.
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional


def _load_local_cloud_env() -> None:
    """Load optional gitignored `.env.cloud` so local machines auto-sync with free HF Dataset storage."""
    env_file = Path(__file__).resolve().parent.parent / ".env.cloud"
    if not env_file.exists():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and not os.environ.get(k):
                os.environ[k] = v
    except Exception:
        pass


def _merge_clips_json_files(local_path: Path, remote_path: Path) -> int:
    """Losslessly merge remote clips.json into local clips.json without overwriting local-only entries."""
    try:
        remote_items = json.loads(remote_path.read_text(encoding="utf-8"))
        if not isinstance(remote_items, list):
            return 0
    except Exception:
        return 0

    local_items = []
    if local_path.exists():
        try:
            loaded = json.loads(local_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                local_items = loaded
        except Exception:
            local_items = []

    seen_ids = {str(c.get("id") or "") for c in local_items if c.get("id")}
    seen_keys = {
        (str(c.get("title") or "").strip().lower(), str(c.get("page_url") or "").strip())
        for c in local_items
    }
    added = 0
    for item in remote_items:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("id") or "")
        key = (str(item.get("title") or "").strip().lower(), str(item.get("page_url") or "").strip())
        if (cid and cid in seen_ids) or key in seen_keys:
            continue
        local_items.append(item)
        if cid:
            seen_ids.add(cid)
        seen_keys.add(key)
        added += 1

    if added > 0 or not local_path.exists():
        local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_f = local_path.with_suffix(".json.tmp")
        tmp_f.write_text(json.dumps(local_items, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_f, local_path)
    return added


class CloudStateSync:
    """Automatic debounced Pull-Merge-Push state sync between local disk and a private HF Dataset."""

    def __init__(
        self,
        lake_db_path: Path,
        live_ckpt_path: Path,
        versions_dir: Path,
        clips_json_path: Path,
        debounce_sec: Optional[float] = None,
        on_remote_merged: Optional[Callable[[], None]] = None,
    ) -> None:
        _load_local_cloud_env()
        self.lake_db_path = Path(lake_db_path)
        self.live_ckpt_path = Path(live_ckpt_path)
        self.versions_dir = Path(versions_dir)
        self.clips_json_path = Path(clips_json_path)
        self.on_remote_merged = on_remote_merged

        self.token = (os.environ.get("HF_TOKEN") or "").strip()
        self.repo_id = (os.environ.get("HF_STATE_REPO") or "").strip()
        self.enabled = bool(self.token and self.repo_id)
        self.debounce_sec = float(
            debounce_sec if debounce_sec is not None else os.environ.get("HF_SYNC_DEBOUNCE_SEC", "25")
        )

        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None
        self._pending_reason: str = ""
        self.restored_on_boot: bool = False
        self.last_sync_at: str = ""
        self.last_error: str = ""
        self.sync_count: int = 0

    def _get_api(self):
        from huggingface_hub import HfApi

        return HfApi(token=self.token)

    def get_status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "repo_id": self.repo_id if self.enabled else "",
            "restored_on_boot": self.restored_on_boot,
            "last_sync_at": self.last_sync_at,
            "last_error": self.last_error,
            "sync_count": self.sync_count,
        }

    def restore_on_startup(self) -> bool:
        """Download saved Live Data Lake & promoted model checkpoint on cloud boot."""
        if not self.enabled:
            return False
        try:
            from huggingface_hub import snapshot_download

            api = self._get_api()
            api.create_repo(
                repo_id=self.repo_id,
                repo_type="dataset",
                private=True,
                exist_ok=True,
            )

            with tempfile.TemporaryDirectory(prefix="nampm_hf_restore_") as tmp:
                tmp_path = Path(tmp)
                snapshot_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    local_dir=str(tmp_path),
                    token=self.token,
                    allow_patterns=["lake.db", "M8_NAM_PM_v2_live.pt", "clips.json", "versions/*.pt"],
                )

                restored_any = False

                remote_db = tmp_path / "lake.db"
                if remote_db.exists() and remote_db.stat().st_size > 0:
                    self.lake_db_path.parent.mkdir(parents=True, exist_ok=True)
                    if self.lake_db_path.exists() and self.lake_db_path.stat().st_size > 0:
                        from src.continual_learning import LiveDataLake

                        lake_tmp = LiveDataLake(
                            lake_dir=self.lake_db_path.parent,
                            versions_dir=self.versions_dir,
                        )
                        merge_info = lake_tmp.merge_from_sqlite_bytes(remote_db.read_bytes())
                        print(f"[CloudSync] Lossless merge from cloud lake.db: {merge_info}", flush=True)
                    else:
                        shutil.copy2(remote_db, self.lake_db_path)
                    restored_any = True

                remote_ckpt = tmp_path / "M8_NAM_PM_v2_live.pt"
                if remote_ckpt.exists() and remote_ckpt.stat().st_size > 0:
                    self.live_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                    if not self.live_ckpt_path.exists() or remote_ckpt.stat().st_mtime >= self.live_ckpt_path.stat().st_mtime:
                        shutil.copy2(remote_ckpt, self.live_ckpt_path)
                        restored_any = True

                remote_clips = tmp_path / "clips.json"
                if remote_clips.exists() and remote_clips.stat().st_size > 0:
                    added_clips = _merge_clips_json_files(self.clips_json_path, remote_clips)
                    if added_clips > 0 or not self.clips_json_path.exists():
                        restored_any = True

                remote_vers = tmp_path / "versions"
                if remote_vers.exists() and remote_vers.is_dir():
                    self.versions_dir.mkdir(parents=True, exist_ok=True)
                    for pt in remote_vers.glob("*.pt"):
                        shutil.copy2(pt, self.versions_dir / pt.name)
                        restored_any = True

                self.restored_on_boot = restored_any
                self.last_error = ""
                print(
                    f"[CloudSync] Startup restore from '{self.repo_id}' completed (restored={restored_any})",
                    flush=True,
                )
                return restored_any
        except Exception as exc:
            self.last_error = str(exc)
            print(f"[CloudSync] Startup restore skipped ({self.repo_id}): {exc}", flush=True)
            return False

    def schedule_sync(self, reason: str = "update", immediate: bool = False) -> None:
        """Schedule a non-blocking debounced upload to Hugging Face Dataset."""
        if not self.enabled:
            return
        with self._lock:
            self._pending_reason = reason
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            delay = 0.5 if immediate else max(2.0, self.debounce_sec)
            self._timer = threading.Timer(delay, self._run_scheduled_sync)
            self._timer.daemon = True
            self._timer.start()

    def _run_scheduled_sync(self) -> None:
        with self._lock:
            reason = self._pending_reason or "auto"
            self._timer = None
        self.sync_now(reason=reason)

    def _pull_merge_remote_lake(self) -> int:
        """Pull remote lake.db before upload and losslessly merge into local lake.db so parallel devices never clobber each other."""
        if not self.enabled or not self.lake_db_path.exists():
            return 0
        try:
            from huggingface_hub import hf_hub_download

            with tempfile.TemporaryDirectory(prefix="nampm_hf_premerge_") as pre_tmp:
                remote_file = hf_hub_download(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    filename="lake.db",
                    token=self.token,
                    local_dir=pre_tmp,
                )
                rpath = Path(remote_file)
                if rpath.exists() and rpath.stat().st_size > 0:
                    from src.continual_learning import LiveDataLake

                    lake_tmp = LiveDataLake(
                        lake_dir=self.lake_db_path.parent,
                        versions_dir=self.versions_dir,
                    )
                    info = lake_tmp.merge_from_sqlite_bytes(rpath.read_bytes())
                    merged_cnt = int(info.get("items_added", 0)) + int(info.get("pairs_added", 0)) + int(info.get("pairs_updated", 0))
                    if merged_cnt > 0 and self.on_remote_merged is not None:
                        try:
                            self.on_remote_merged()
                        except Exception:
                            pass
                    return merged_cnt
        except Exception:
            # Remote lake.db may not exist yet on first sync, or network momentarily flaky — proceed safely
            return 0
        return 0

    def sync_now(self, reason: str = "manual") -> bool:
        """Pull-merge remote SQLite (lossless multi-device safety), then atomically snapshot & upload in 1 commit."""
        if not self.enabled:
            return False
        if not self._lock.acquire(blocking=False):
            return False
        try:
            # Lossless Pull -> Merge before Push prevents last-write-wins overwrites across devices!
            self._pull_merge_remote_lake()

            with tempfile.TemporaryDirectory(prefix="nampm_hf_upload_") as tmp:
                stage = Path(tmp)
                files_staged = 0

                if self.lake_db_path.exists():
                    dst_db = stage / "lake.db"
                    src_conn = sqlite3.connect(str(self.lake_db_path), timeout=20)
                    dst_conn = sqlite3.connect(str(dst_db))
                    try:
                        src_conn.backup(dst_conn)
                    finally:
                        dst_conn.close()
                        src_conn.close()
                    files_staged += 1

                if self.live_ckpt_path.exists():
                    shutil.copy2(self.live_ckpt_path, stage / "M8_NAM_PM_v2_live.pt")
                    files_staged += 1

                if self.clips_json_path.exists():
                    shutil.copy2(self.clips_json_path, stage / "clips.json")
                    files_staged += 1

                if self.versions_dir.exists():
                    pts = sorted(
                        self.versions_dir.glob("*.pt"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )[:8]
                    if pts:
                        v_stage = stage / "versions"
                        v_stage.mkdir(parents=True, exist_ok=True)
                        for pt in pts:
                            shutil.copy2(pt, v_stage / pt.name)
                            files_staged += 1

                if files_staged == 0:
                    return False

                api = self._get_api()
                api.create_repo(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    private=True,
                    exist_ok=True,
                )
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                api.upload_folder(
                    repo_id=self.repo_id,
                    repo_type="dataset",
                    folder_path=str(stage),
                    commit_message=f"Auto-sync NAM-PM v2 ({reason}) at {now_str}",
                )
                self.last_sync_at = now_str
                self.last_error = ""
                self.sync_count += 1
                print(
                    f"[CloudSync] Synced {files_staged} file(s) to '{self.repo_id}' ({reason})",
                    flush=True,
                )
                return True
        except Exception as exc:
            self.last_error = str(exc)
            print(f"[CloudSync] Upload failed ({reason}): {exc}", flush=True)
            return False
        finally:
            self._lock.release()
