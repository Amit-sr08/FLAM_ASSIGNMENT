@echo off
setlocal enabledelayedexpansion

python main_fit.py
if %ERRORLEVEL% NEQ 0 (
  echo Script failed.
  exit /b 1
)
echo ✓ Finished. See output.txt and curve_graph.png.


