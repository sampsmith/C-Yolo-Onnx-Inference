@echo off
setlocal
cd /d "%~dp0"
title glue_yolo_onnx build
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1" %*
set ERR=%ERRORLEVEL%
echo.
if %ERR% neq 0 (echo BUILD FAILED — error code %ERR%) else (echo BUILD finished.)
echo.
pause
exit /b %ERR%
