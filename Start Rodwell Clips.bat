@echo off
title Rodwell Clips
cd /d "%~dp0"
docker info >nul 2>&1
if errorlevel 1 goto nodocker
curl -s -m 5 http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 echo NOTE: Ollama does not answer. Start Ollama to use the AI features.
if not exist data mkdir data

rem The tools (ffmpeg, Whisper, Python) are already in the rodwell-clips image.
rem They are downloaded again only when that image is missing or its recipe changed.
docker image inspect rodwell-clips >nul 2>&1
if errorlevel 1 goto build
if not exist data\_built\Dockerfile goto remember
fc /b Dockerfile data\_built\Dockerfile >nul 2>&1
if errorlevel 1 goto build
fc /b requirements.txt data\_built\requirements.txt >nul 2>&1
if errorlevel 1 goto build
goto run

:build
echo Downloading and building the tools. This can take a long time, but only once...
docker build -t rodwell-clips .
if errorlevel 1 goto badbuild

:remember
if not exist data\_built mkdir data\_built
copy /y Dockerfile data\_built\Dockerfile >nul
copy /y requirements.txt data\_built\requirements.txt >nul

:run
for /f %%i in ('docker ps -q --filter "publish=8000"') do docker stop %%i >nul
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8000"
echo.
echo Studio: http://localhost:8000    Keep this window open. Press Ctrl+C to stop.
docker run --rm -p 8000:8000 --add-host=host.docker.internal:host-gateway -v "%cd%\data:/app/data" -v "%cd%\app.py:/app/app.py:ro" -v "%cd%\static:/app/static:ro" -v "%cd%\models:/app/models:ro" rodwell-clips
echo.
echo The studio has stopped.
pause
exit /b 0

:nodocker
echo Docker Desktop is not running. Start it, wait until it is ready, then open this file again.
pause
exit /b 1

:badbuild
echo.
echo The build failed. The reason is in the messages above.
pause
exit /b 1
