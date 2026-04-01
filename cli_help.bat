@echo off
REM Double-clicking yolo_onnx_cli.exe alone does nothing useful (no args). This shows help and waits.
cd /d "%~dp0build\Release"
title yolo_onnx_cli
if not exist yolo_onnx_cli.exe (
  echo Run build.bat first — yolo_onnx_cli.exe was not found.
  echo.
  pause
  exit /b 1
)
echo Example:
echo   yolo_onnx_cli.exe --model your.onnx --image photo.jpg --json
echo.
yolo_onnx_cli.exe --help
echo.
pause
