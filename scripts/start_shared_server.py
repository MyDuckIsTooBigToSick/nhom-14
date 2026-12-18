"""One-click Smart Team Server Launcher for NAM-PM v2 (0 VND, Zero-Paste Auto-Discovery).

What this script does automatically:
  1. Ensures `cloudflared.exe` (official Cloudflare Quick Tunnel) is available in `.venv/Scripts/`.
  2. Starts `src.web_app` (0.0.0.0:8000) if not already listening — which automatically
     restores & syncs `lake.db` + promoted `M8_NAM_PM_v2_live.pt` with the free private
     Hugging Face Dataset configured in `.env.cloud`!
  3. Opens a free HTTPS Quick Tunnel (`https://xxxx.trycloudflare.com`) and IMMEDIATELY
     publishes `server.json` to the clean orphan branch `live-endpoint` on GitHub so all
     3 teammates' Chrome Extensions auto-discover and connect silently — ZERO Zalo link
     copy-pasting, ZERO clicking "May chu"!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
VENV_PY = ROOT_DIR / ".venv" / "Scripts" / "python.exe"
CF_LOCAL = ROOT_DIR / ".venv" / "Scripts" / "cloudflared.exe"
CF_DOWNLOAD_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
HEALTH_URL = "http://127.0.0.1:8000/api/health"
TUNNEL_RE = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com", re.IGNORECASE)


def _is_server_healthy(timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _ensure_cloudflared() -> Path:
    if CF_LOCAL.exists():
        return CF_LOCAL
    found = shutil.which("cloudflared")
    if found:
        return Path(found)
    print("[1/3] Dang tai cloudflared.exe chinh hang Cloudflare (~40 MB, chi tai 1 lan)...", flush=True)
    CF_LOCAL.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CF_DOWNLOAD_URL, str(CF_LOCAL))
    print(f"      Da tai xong: {CF_LOCAL}", flush=True)
    return CF_LOCAL


def _ensure_backend_running() -> subprocess.Popen | None:
    if _is_server_healthy():
        print("[2/3] May chu AI NAM-PM v2 dang chay san tai cong 8000!", flush=True)
        return None
    print("[2/3] Dang khoi dong may chu AI NAM-PM v2 (tu dong dong bo tri nho dam may)...", flush=True)
    env = os.environ.copy()
    env.setdefault("HF_HUB_DISABLE_XET", "1")
    env["NAMPM_HOST"] = "0.0.0.0"
    env["NAMPM_PORT"] = "8000"
    py_exe = str(VENV_PY) if VENV_PY.exists() else sys.executable
    proc = subprocess.Popen(
        [py_exe, "-m", "src.web_app"],
        cwd=str(ROOT_DIR),
        env=env,
    )
    for _ in range(90):
        if _is_server_healthy():
            print("      May chu AI NAM-PM v2 da san sang!", flush=True)
            return proc
        if proc.poll() is not None:
            raise RuntimeError("May chu NAM-PM v2 dung dot ngot khi khoi dong.")
        time.sleep(1.0)
    print("      [Canh bao] May chu khoi dong hoi cham, van tiep tuc mo ket noi...", flush=True)
    return proc


def _get_origin_remote_url() -> str:
    try:
        out = subprocess.check_output(
            ["git", "remote", "get-url", "origin"],
            cwd=str(ROOT_DIR),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out
    except Exception:
        return ""


def publish_live_endpoint(server_url: str, remote_url: str | None = None) -> bool:
    """Publish current tunnel URL to clean orphan branch `live-endpoint` without touching `main`."""
    remote = remote_url or _get_origin_remote_url()
    if not remote:
        print("      [Luu y] Khong tim thay git remote 'origin' de tu phat link.", flush=True)
        return False

    payload = {
        "serverUrl": server_url.rstrip("/"),
        "updatedAt": datetime.now().astimezone().isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "model": "NAM-PM v2",
    }
    try:
        with tempfile.TemporaryDirectory(prefix="nampm_live_ep_") as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "server.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.setdefault("GIT_AUTHOR_NAME", "NAM-PM Auto-Discovery")
            env.setdefault("GIT_AUTHOR_EMAIL", "nampm-bot@nhom14.local")
            env.setdefault("GIT_COMMITTER_NAME", "NAM-PM Auto-Discovery")
            env.setdefault("GIT_COMMITTER_EMAIL", "nampm-bot@nhom14.local")

            def _git(*cmd: str) -> None:
                subprocess.run(
                    ["git", *cmd],
                    cwd=str(tmp_path),
                    env=env,
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )

            _git("init", "-b", "live-endpoint")
            _git("add", "server.json")
            _git("commit", "-m", f"live: {payload['serverUrl']} ({payload['updatedAt']})")
            _git("push", "--force", remote, "live-endpoint:live-endpoint")
        return True
    except Exception as exc:
        print(f"      [Luu y] Khong tu phat duoc link len GitHub ({exc})", flush=True)
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Start NAM-PM v2 shared team server with auto-discovery")
    parser.add_argument("--publish-url-only", default="", help="Publish a specific already-running tunnel URL and exit")
    args = parser.parse_args()

    if args.publish_url_only:
        ok = publish_live_endpoint(args.publish_url_only)
        print(f"[AutoDiscovery] publish({args.publish_url_only}) -> {'OK' if ok else 'FAIL'}", flush=True)
        return 0 if ok else 1

    print("========================================================================", flush=True)
    print("  NAM-PM v2 - MAY CHU CHUNG THONG MINH CHO CA 4 THANH VIEN (0 DONG)", flush=True)
    print("  Tu dong ket noi ngam (khong can dan link) + Tu dong luu dam may HF", flush=True)
    print("========================================================================", flush=True)
    print(flush=True)

    cf_exe = _ensure_cloudflared()
    print(f"[1/3] Da san sang Cloudflare Tunnel: {cf_exe}", flush=True)
    backend_proc = _ensure_backend_running()

    print("[3/3] Dang tao ket noi HTTPS cong khai & tu dong bao cho 3 ban cung nhom...", flush=True)
    cf_proc = subprocess.Popen(
        [str(cf_exe), "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:8000"],
        cwd=str(ROOT_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    published_url = ""
    try:
        assert cf_proc.stdout is not None
        for line in cf_proc.stdout:
            m = TUNNEL_RE.search(line)
            if m and not published_url:
                published_url = m.group(0)
                print(flush=True)
                print("========================================================================", flush=True)
                print(f"  LINK MAY CHU CHUNG: {published_url}", flush=True)
                ok = publish_live_endpoint(published_url)
                if ok:
                    print("  [TU DONG KET NOI] Da cap nhat len GitHub! 3 ban cung nhom KHONG CAN", flush=True)
                    print("  copy hay dan link — cu mo Shopee/Lazada la tien ich tu noi vao ngay!", flush=True)
                else:
                    print("  [DU PHONG] Ban co the gui link tren vao Zalo neu can.", flush=True)
                print("  (Giu cua so nay mo khi nhom dang dung. Nhan Ctrl+C de tat.)", flush=True)
                print("========================================================================", flush=True)
                print(flush=True)
            elif "Registered tunnel connection" in line:
                print("  [Cloudflare] Duong ham da thong suot! San sang phuc vu ca 4 thanh vien.", flush=True)
    except KeyboardInterrupt:
        print("\n[THONG BAO] Dang dung may chu chung...", flush=True)
    finally:
        if cf_proc.poll() is None:
            cf_proc.terminate()
        if backend_proc is not None and backend_proc.poll() is None:
            backend_proc.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
