@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul
cd /d "%~dp0"
set HF_HUB_DISABLE_XET=1
set NAMPM_HOST=0.0.0.0
set NAMPM_PORT=8000

if not exist ".venv\Scripts\python.exe" (
  echo [THONG BAO] Chua thay moi truong .venv. Hay bam dup Cai_Dat_Moi_Truong_Lan_Dau.bat truoc!
  pause
  exit /b 1
)

echo ========================================================================
echo   NAM-PM v2 - BAT MAY CHU CHUNG CHO CA 4 THANH VIEN (MIEN PHI 0 DONG)
echo ========================================================================
echo.

REM 1. Tim hoac tu dong tai cloudflared.exe chinh hang Cloudflare (khong can tai khoan)
set "CF_EXE="
if exist ".venv\Scripts\cloudflared.exe" (
  set "CF_EXE=.venv\Scripts\cloudflared.exe"
) else (
  for /f "delims=" %%I in ('where cloudflared 2^>nul') do (
    if not defined CF_EXE set "CF_EXE=%%I"
  )
)

if not defined CF_EXE (
  echo [1/3] Dang tai Cloudflare Quick Tunnel chinh hang (~40 MB, chi tai 1 lan)...
  powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; " ^
    "Invoke-WebRequest -Uri 'https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe' -OutFile '.venv\Scripts\cloudflared.exe' -UseBasicParsing"
  if not exist ".venv\Scripts\cloudflared.exe" (
    echo [LOI] Khong tai duoc cloudflared.exe. Kiem tra ket noi mang va thu lai!
    pause
    exit /b 1
  )
  set "CF_EXE=.venv\Scripts\cloudflared.exe"
  echo       Da tai xong: .venv\Scripts\cloudflared.exe
) else (
  echo [1/3] Da co san Cloudflare Tunnel: %CF_EXE%
)

REM 2. Kiem tra may chu NAM-PM cong 8000; neu chua chay thi tu khoi dong
powershell -NoProfile -Command "try { $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { exit 0 } else { exit 1 } } catch { exit 1 }" >nul 2>&1
if errorlevel 1 (
  echo [2/3] Dang khoi dong may chu AI NAM-PM v2 tai cong 8000...
  start "NAM-PM v2 Server (Cong 8000 - Giu cua so nay mo)" cmd /k ".venv\Scripts\python.exe -m src.web_app"
  echo       Dang cho nap mo hinh CLIP + Cross-Encoder + NAM-PM v2...
  powershell -NoProfile -Command ^
    "$ok = $false; for ($i=0; $i -lt 90; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8000/api/health' -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok = $true; break } } catch {}; Start-Sleep -Seconds 1 }; if (-not $ok) { exit 1 }"
  if errorlevel 1 (
    echo [CANH BAO] May chu dang khoi dong cham hon binh thuong, van tiep tuc mo duong ham...
  ) else (
    echo       May chu AI NAM-PM v2 da san sang!
  )
) else (
  echo [2/3] May chu AI NAM-PM v2 dang chay san tai cong 8000!
)

echo.
echo [3/3] Dang tao link HTTPS cong khai cho ca 4 thanh vien...
echo.
echo ------------------------------------------------------------------------
echo   HUONG DAN NHANH CHO 3 BAN CUNG NHOM (KHONG CAN CAI PYTHON / GPU):
echo   1. Copy dong link dang  https://xxxxx.trycloudflare.com  hien ra ben duoi
echo      va gui vao nhom Zalo.
echo   2. 3 ban cai thu muc chrome_extension vao Chrome/Edge -^> bam icon NAM-PM
echo      -^> bam nut "May chu" goc tren phai -^> dan link -^> bam "Luu & ket noi".
echo   3. Tu luc do, ca 4 nguoi luot Shopee/Lazada binh thuong: du lieu tu do
echo      ve chung 1 may chu nay va tu hoc (Continual Learning) ngay lap tuc!
echo   (Giu cua so nay mo trong luc nhom dang dung. Nhan Ctrl+C de tat link.)
echo ------------------------------------------------------------------------
echo.

"%CF_EXE%" tunnel --no-autoupdate --url http://127.0.0.1:8000
pause
