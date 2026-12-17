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
echo   NAM-PM Workbench (Nhom 14 - ICTU)
echo   May chu dang khoi dong tai http://127.0.0.1:8000
echo   (Lan dau tren may moi se tu dong tai CLIP & mCLIP tu Hugging Face)
echo   (Nhan Ctrl+C trong cua so nay de dung may chu)
echo ============================================================

start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 6; Start-Process 'http://127.0.0.1:8000'"
".venv\Scripts\python.exe" -m src.web_app
pause
