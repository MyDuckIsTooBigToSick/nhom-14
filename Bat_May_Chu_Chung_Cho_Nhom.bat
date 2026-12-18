@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "HF_HUB_DISABLE_XET=1"

if not exist ".venv\Scripts\python.exe" goto :NO_VENV

".venv\Scripts\python.exe" scripts\start_shared_server.py
echo.
pause
exit /b 0

:NO_VENV
echo [THONG BAO] Chua thay moi truong .venv. Hay bam dup Cai_Dat_Moi_Truong_Lan_Dau.bat truoc!
pause
exit /b 1
