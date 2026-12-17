@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ====================================================================
echo   NAM-PM DEMO - NHOM 14 (Shopee / Lazada Multimodal Product Matching)
echo ====================================================================
echo Dang khoi dong server Demo va tao link cong khai cho nhom...
echo Giu cua so nay mo khi cac thanh vien dang truy cap link web!
echo.
set PYTHONUNBUFFERED=1
set HF_HUB_DISABLE_XET=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
".venv\Scripts\python.exe" -m src.demo_app
pause
