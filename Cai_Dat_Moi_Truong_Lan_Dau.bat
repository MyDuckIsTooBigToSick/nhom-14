@echo off
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_DISABLE_XET=1

echo ============================================================
echo   CAI DAT MOI TRUONG LAN DAU - NAM-PM WORKBENCH (NHOM 14)
echo ============================================================

set PY_CMD=python
py -3.12 --version >nul 2>&1
if not errorlevel 1 set PY_CMD=py -3.12

%PY_CMD% --version >nul 2>&1
if errorlevel 1 (
  echo [LOI] May chua cai Python 3.10+. Hay tai Python tai https://www.python.org/downloads/
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Dang tao moi truong ao .venv...
  %PY_CMD% -m venv .venv
)

echo [2/3] Dang cap nhat pip...
".venv\Scripts\python.exe" -m pip install --upgrade pip

echo [3/3] Dang cai dat thu vien tu requirements.txt...
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo.
echo ============================================================
echo   CAI DAT THANH CONG!
echo   Bay gio hay bam dup vao file Mo_App_ThucTe_Nhom14.bat de chay.
echo ============================================================
pause
