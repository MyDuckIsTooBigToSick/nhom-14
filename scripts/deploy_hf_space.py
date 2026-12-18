"""One-click 24/7 Free Cloud Deployer for NAM-PM v2 on Hugging Face Spaces.

Creates (or updates):
  1. A FREE private Hugging Face Dataset repo (`<user>/nampm-nhom14-state`) to
     persist `lake.db`, promoted `M8_NAM_PM_v2_live.pt`, and `clips.json` across
     restarts with zero data loss.
  2. A FREE public Docker Space (`<user>/nampm-nhom14`, 16GB RAM / 2 vCPU, 0 VND)
     with permanent HTTPS URL `https://<user>-nampm-nhom14.hf.space`.
  3. Automatically configures Space Secrets (`HF_TOKEN`, `HF_STATE_REPO`),
     seeds the cloud state with local learned data, and writes the permanent
     URL into `chrome_extension/server_config.json` so all 4 teammates connect
     automatically without ever pasting links again!
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT_DIR / "src"
WEB_UI_DIR = ROOT_DIR / "web_ui"
CKPT_DIR = ROOT_DIR / "checkpoints"
VN_DIR = ROOT_DIR / "data" / "vn_lazada"
LAKE_DB = ROOT_DIR / "data" / "live_lake" / "lake.db"
LIVE_CKPT = CKPT_DIR / "M8_NAM_PM_v2_live.pt"
VERSIONS_DIR = CKPT_DIR / "versions"
CLIPS_JSON = ROOT_DIR / "data" / "clipped_items" / "clips.json"
EXT_CFG_PATH = ROOT_DIR / "chrome_extension" / "server_config.json"

SPACE_README_TEMPLATE = """---
title: NAM-PM v2 Workbench (Nhom 14 - ICTU)
emoji: 🛒
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
---

# NAM-PM v2 · Đối khớp Sản phẩm Đa phương thức Thích nghi Nhiễu (Nhóm 14)

Máy chủ đám mây chạy 24/7 phục vụ tiện ích Shopee/Lazada và vòng lặp Tự học Liên tục (**Continual Learning**) cho cả 4 thành viên.
"""


def _space_direct_url(username: str, space_name: str) -> str:
    slug = re.sub(r"[^a-z0-9-]+", "-", f"{username}-{space_name}".lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return f"https://{slug}.hf.space"


def _seed_cloud_state(api, state_repo_id: str) -> int:
    with tempfile.TemporaryDirectory(prefix="nampm_seed_state_") as tmp:
        stage = Path(tmp)
        count = 0
        if LAKE_DB.exists():
            dst_db = stage / "lake.db"
            src_conn = sqlite3.connect(str(LAKE_DB), timeout=20)
            dst_conn = sqlite3.connect(str(dst_db))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()
            count += 1
        if LIVE_CKPT.exists():
            shutil.copy2(LIVE_CKPT, stage / "M8_NAM_PM_v2_live.pt")
            count += 1
        if CLIPS_JSON.exists():
            shutil.copy2(CLIPS_JSON, stage / "clips.json")
            count += 1
        if VERSIONS_DIR.exists():
            pts = sorted(VERSIONS_DIR.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
            if pts:
                v_dir = stage / "versions"
                v_dir.mkdir(parents=True, exist_ok=True)
                for pt in pts:
                    shutil.copy2(pt, v_dir / pt.name)
                    count += 1
        if count > 0:
            api.upload_folder(
                repo_id=state_repo_id,
                repo_type="dataset",
                folder_path=str(stage),
                commit_message="Initial seed of local NAM-PM v2 Live Data Lake & promoted model",
            )
        return count


def _stage_space_bundle(stage_dir: Path) -> None:
    (stage_dir / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")
    shutil.copy2(ROOT_DIR / "Dockerfile", stage_dir / "Dockerfile")
    shutil.copy2(ROOT_DIR / "requirements_cloud.txt", stage_dir / "requirements_cloud.txt")
    shutil.copy2(ROOT_DIR / ".dockerignore", stage_dir / ".dockerignore")

    shutil.copytree(
        SRC_DIR,
        stage_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copytree(
        WEB_UI_DIR,
        stage_dir / "web_ui",
        ignore=shutil.ignore_patterns("__pycache__"),
    )

    # Copy base checkpoints & replay buffer (skip runtime live checkpoint / versions — those live in HF_STATE_REPO!)
    dst_ckpt = stage_dir / "checkpoints"
    dst_ckpt.mkdir(parents=True, exist_ok=True)
    needed_ckpts = [
        "M8_NAM_PM_v2.pt",
        "M4_Naive_VN.pt",
        "M4_Naive_Fusion.pt",
        "M7_NAM_PM_VN.pt",
        "M7_NAM_PM_Full.pt",
        "cue_scalers_vn.npz",
        "cue_scalers.npz",
        "t0_replay_buffer.npz",
    ]
    for name in needed_ckpts:
        src_f = CKPT_DIR / name
        if src_f.exists():
            shutil.copy2(src_f, dst_ckpt / name)

    # Copy vn_lazada index/parquet files + bundle 3,200 thumbnails into 1 fast archive for instant HF upload!
    dst_vn = stage_dir / "data" / "vn_lazada"
    dst_vn.mkdir(parents=True, exist_ok=True)
    for item in VN_DIR.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_vn / item.name)
    img_dir = VN_DIR / "images"
    if img_dir.exists() and img_dir.is_dir():
        tar_path = dst_vn / "images.tar.gz"
        print("      Dang nen nhanh kho anh catalog (images.tar.gz) de day len dam may trong vai giay...")
        with tarfile.open(tar_path, "w:gz", compresslevel=3) as tf:
            tf.add(img_dir, arcname="images")


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy NAM-PM v2 24/7 onto Free Hugging Face Spaces")
    parser.add_argument("--token", default="", help="Hugging Face Write token (hf_...)")
    parser.add_argument("--space-name", default="nampm-nhom14", help="Space repo name (default: nampm-nhom14)")
    parser.add_argument("--no-git-push", action="store_true", help="Do not auto-push extension config to GitHub")
    args = parser.parse_args()

    from huggingface_hub import HfApi

    print("========================================================================")
    print("  TRIEN KHAI NAM-PM v2 LEN DAM MAY 24/7 MIEN PHI (HUGGING FACE SPACES)")
    print("========================================================================")
    print()

    token = (args.token or os.environ.get("HF_TOKEN") or "").strip()
    if not token:
        print("De dua AI len dam may 24/7 mien phi (16GB RAM, 0 dong, khong can the),")
        print("ban chi can 1 ma Write Token cua tai khoan Hugging Face:")
        print("  1. Mo trang https://huggingface.co/settings/tokens")
        print("  2. Bam 'Create new token' -> chon loai 'Write' -> dat ten bat ky -> bam Create.")
        print("  3. Copy ma bat dau bang hf_... va dan vao ben duoi.")
        print()
        open_ans = input("Ban co muon tu mo trinh duyet den trang lay Token khong? (y/n) [y]: ").strip().lower()
        if open_ans in ("", "y", "yes"):
            webbrowser.open("https://huggingface.co/settings/tokens")
        token = getpass.getpass("Dan Hugging Face Write Token (khong hien ky tu khi go, bam Enter): ").strip()
        if not token:
            token = input("Hoac dan Token hien ro tai day roi bam Enter: ").strip()

    if not token.startswith("hf_"):
        print("[LOI] Token khong hop le (phai bat dau bang hf_...).")
        return 1

    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        print(f"[LOI] Khong xac thuc duoc Token Hugging Face: {exc}")
        return 1

    username = who.get("name") or ""
    if not username:
        print("[LOI] Khong doc duoc ten tai khoan Hugging Face.")
        return 1

    space_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", args.space_name).strip("-") or "nampm-nhom14"
    space_repo_id = f"{username}/{space_name}"
    state_repo_id = f"{username}/{space_name}-state"
    direct_url = _space_direct_url(username, space_name)

    print(f"[1/5] Dang nhap thanh cong tai khoan: {username}")
    print(f"      - May chu AI 24/7 : https://huggingface.co/spaces/{space_repo_id}")
    print(f"      - Link co dinh    : {direct_url}")
    print(f"      - Kho luu du lieu : {state_repo_id} (rieng tu, mien phi)")
    print()

    print("[2/5] Dang tao kho luu du lieu rieng tu & dong bo tri nho AI hien tai...")
    api.create_repo(repo_id=state_repo_id, repo_type="dataset", private=True, exist_ok=True)
    seeded = _seed_cloud_state(api, state_repo_id)
    print(f"      Da sao luu {seeded} tep du lieu hoc (lake.db / model) len dam may!")

    print("[3/5] Dang tao Docker Space mien phi & cai dat Secret tu dong...")
    api.create_repo(
        repo_id=space_repo_id,
        repo_type="space",
        space_sdk="docker",
        private=False,
        exist_ok=True,
    )
    api.add_space_secret(repo_id=space_repo_id, key="HF_TOKEN", value=token)
    api.add_space_secret(repo_id=space_repo_id, key="HF_STATE_REPO", value=state_repo_id)
    print("      Da cai dat tu dong HF_TOKEN va HF_STATE_REPO!")

    print("[4/5] Dang dong goi & day ma nguon AI len Hugging Face Spaces...")
    with tempfile.TemporaryDirectory(prefix="nampm_hf_space_") as tmp:
        stage_dir = Path(tmp)
        _stage_space_bundle(stage_dir)
        api.upload_folder(
            repo_id=space_repo_id,
            repo_type="space",
            folder_path=str(stage_dir),
            commit_message="Deploy NAM-PM v2 Workbench 24/7 Cloud (Docker + Auto Cloud Sync)",
        )
    print("      Da day len Space thanh cong! Hugging Face dang tu dong build (~3-5 phut).")

    print("[5/5] Dang gan cung link 24/7 vao tien ich Chrome/Edge cho ca 4 thanh vien...")
    cfg = {
        "defaultServerUrl": direct_url,
        "cloudServerUrl": direct_url,
        "spacePageUrl": f"https://huggingface.co/spaces/{space_repo_id}",
    }
    EXT_CFG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"      Da cap nhat {EXT_CFG_PATH.relative_to(ROOT_DIR)} -> {direct_url}")

    if not args.no_git_push:
        try:
            subprocess.run(["git", "add", str(EXT_CFG_PATH)], cwd=str(ROOT_DIR), check=True)
            diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT_DIR))
            if diff.returncode != 0:
                subprocess.run(
                    ["git", "commit", "-m", f"chore(extension): set permanent 24/7 cloud server URL ({direct_url})"],
                    cwd=str(ROOT_DIR),
                    check=True,
                )
                subprocess.run(["git", "push", "origin", "main"], cwd=str(ROOT_DIR), check=True)
                print("      Da tu dong push link co dinh moi len GitHub cho ca nhom!")
        except Exception as exc:
            print(f"      [Luu y] Chua tu push len GitHub duoc ({exc}) — ban co the tu git push sau.")

    print()
    print("========================================================================")
    print("  HOAN TAT 100%! TU GIO KHONG AI CAN BAT MAY TINH HAY DAN LINK NUA!")
    print("========================================================================")
    print(f"  1. Theo doi tien do build (cho chu 'Running' mau xanh ~3-5 phut):")
    print(f"     https://huggingface.co/spaces/{space_repo_id}")
    print(f"  2. Link Workbench co dinh vinh vien cua Nhom 14:")
    print(f"     {direct_url}")
    print("  3. Ca 4 ban chi can pull GitHub -> Tai lai (Reload) thu muc chrome_extension")
    print("     1 LAN DUY NHAT -> luot Shopee/Lazada 24/7 la tu dong hoc chung!")
    print("========================================================================")
    webbrowser.open(f"https://huggingface.co/spaces/{space_repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
