@echo off
rem ======================================================================
rem  DualKey - one-click setup and launch
rem  First run : installs Python 3.12 (if needed) and all libraries (~10-20 min)
rem  Next runs : starts straight away and opens http://127.0.0.1:8600
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
rem works from inside the DualKey folder, or from next to it (e.g. on the Desktop)
if not exist "backend\run.py" if exist "DualKey\backend\run.py" cd /d "%~dp0DualKey"
if not exist "backend\run.py" if exist "DualKey\DualKey\backend\run.py" cd /d "%~dp0DualKey\DualKey"
if not exist "backend\run.py" if exist "..\DualKey\backend\run.py" cd /d "%~dp0..\DualKey"
title DualKey
echo.
echo  ==========  DualKey  ==========
echo.

rem ---------- 1. check the project files are all here ----------
if not exist "backend\run.py" (
  echo [X] backend\run.py is missing. Unzip the WHOLE zip first, then run this file from inside the DualKey folder.
  goto :fail
)
if not exist "models\arcface\w600k_r50.onnx" (
  echo [X] The "models" folder is missing or incomplete.
  echo     It must be at: %CD%\models
  goto :fail
)
if not exist "frontend\dist\index.html" (
  echo [X] frontend\dist is missing - the website files were not unzipped.
  goto :fail
)

set "VENV=%USERPROFILE%\.dualis_venv"
set "PY=%VENV%\Scripts\python.exe"

rem ---------- 2. already set up? then just launch ----------
if exist "%PY%" (
  "%PY%" -c "import fastapi, uvicorn, torch, speechbrain, faster_whisper, mediapipe, onnxruntime, cv2, librosa, cryptography" >nul 2>&1
  if not errorlevel 1 goto :launch
)

echo [1/3] Looking for Python 3.12 ...
set "BASEPY="
py -3.12 -c "print()" >nul 2>&1 && set "BASEPY=py -3.12"
if not defined BASEPY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASEPY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if not defined BASEPY (
  echo       Python 3.12 not found - installing it with winget ...
  winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
  if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "BASEPY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
)
if not defined BASEPY (
  echo [X] Could not install Python automatically.
  echo     Install Python 3.12 from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^), then run this file again.
  goto :fail
)

echo [2/3] Creating the Python environment ...
if not exist "%PY%" %BASEPY% -m venv "%VENV%"
if not exist "%PY%" (
  echo [X] Could not create the environment at %VENV%
  goto :fail
)

echo [3/3] Installing libraries ^(about 1-2 GB, this takes a while - keep this window open^) ...
"%PY%" -m pip install --upgrade pip
"%PY%" -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 (
  echo.
  echo [!] Exact versions failed - trying the latest compatible versions instead ...
  "%PY%" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  "%PY%" -m pip install facenet-pytorch speechbrain librosa soundfile scipy numpy onnxruntime opencv-python-headless faster-whisper mediapipe fastapi uvicorn python-multipart cryptography
)
"%PY%" -c "import fastapi, uvicorn, torch, speechbrain, faster_whisper, mediapipe, onnxruntime, cv2, librosa, cryptography" || (
  echo [X] Some libraries did not install. Check your internet connection and run this file again.
  goto :fail
)
echo.
echo  Setup complete!

:launch
echo.
echo  Starting DualKey ... the browser opens by itself in about 30 seconds.
echo  Use Google Chrome and click "Allow" for the camera and microphone.
echo  To stop DualKey, close this window.
echo.
curl.exe -s -o nul --max-time 2 http://127.0.0.1:8600/api/health && (
  echo  DualKey is already running - opening the browser.
  start http://127.0.0.1:8600/
  goto :end
)
start "" /b cmd /c "timeout /t 30 /nobreak >nul & start http://127.0.0.1:8600/"
echo  Log file: %APPDATA%\DualKey\logs\server.log
:serve
"%PY%" backend\run.py
rem the server should never exit on its own; if it does, start it again
echo.
echo  DualKey stopped unexpectedly (code %errorlevel%). Restarting in 5 seconds...
timeout /t 5 /nobreak >nul
curl.exe -s -o nul --max-time 2 http://127.0.0.1:8600/api/health && goto :end
goto :serve

:fail
echo.
pause
exit /b 1

:end
endlocal
