@echo off
rem DualKey launcher: starts the backend (which also serves frontend\dist) on http://127.0.0.1:8600
setlocal
cd /d "%~dp0"
set "PY=%USERPROFILE%\.dualis_venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Python venv not found at %PY%
  echo Create it and install: torch facenet-pytorch speechbrain librosa onnxruntime opencv-python-headless faster-whisper fastapi uvicorn cryptography python-multipart mediapipe
  pause
  exit /b 1
)
if not exist "frontend\dist\index.html" echo [warning] frontend\dist not built yet - only the API will be available.
rem already running (e.g. started twice)? then just open the browser
curl.exe -s -o nul --max-time 2 http://127.0.0.1:8600/api/health && (
  echo DualKey is already running - opening the browser.
  start http://127.0.0.1:8600/
  exit /b 0
)
start "" /b cmd /c "timeout /t 25 /nobreak >nul & start http://127.0.0.1:8600/"
echo Log file: %APPDATA%\DualKey\logs\server.log    (close this window to stop DualKey)
:serve
"%PY%" backend\run.py
rem the server should never exit on its own; if it does, log it and start it again
echo [%date% %time%] DualKey server exited with code %errorlevel% - restarting in 5 s >> "%APPDATA%\DualKey\logs\server.log"
echo.
echo  DualKey stopped unexpectedly (code %errorlevel%). Restarting in 5 seconds... see %APPDATA%\DualKey\logs\server.log
timeout /t 5 /nobreak >nul
curl.exe -s -o nul --max-time 2 http://127.0.0.1:8600/api/health && exit /b 0
goto :serve
endlocal
