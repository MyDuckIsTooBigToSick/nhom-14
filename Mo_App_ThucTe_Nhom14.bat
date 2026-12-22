@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_DISABLE_XET=1

if not exist ".venv\Scripts\python.exe" (
  echo [THONG BAO] Chua thay moi truong .venv. Hay bam dup Cai_Dat_Moi_Truong_Lan_Dau.bat truoc!
  pause
  exit /b 1
)

echo ============================================================
echo   NAM-PM v2 Workbench (Nhom 14 - ICTU)
echo   May chu dang khoi dong tai http://127.0.0.1:8000
echo   (Dang nap CLIP + mCLIP + Cross-Encoder + OCR len GPU, khoang 12-20 giay...)
echo   (Trinh duyet se tu dong mo ngay khi may chu san sang. Nhan Ctrl+C de dung.)
echo ============================================================

start "" powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 120; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"
".venv\Scripts\python.exe" -m src.web_app
pause
