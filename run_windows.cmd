@echo off
setlocal
cd /d "%~dp0"
set "RUN_DEVICE=cpu"
if /I "%~1"=="cuda" set "RUN_DEVICE=cuda"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -u run_models.py --device %RUN_DEVICE% --threads 4 > outputs\run.log 2>&1
if errorlevel 1 goto fail
".venv\Scripts\python.exe" verify_results.py
if errorlevel 1 goto fail
".venv\Scripts\python.exe" build_report.py
if errorlevel 1 goto fail
echo Done. Open outputs\Breast_Cancer_Triage_Report.docx or outputs\figures.
echo Export the updated Word report to PDF. The bundled PDF describes the original run.
pause
exit /b 0
:fail
echo Run stopped. Check outputs\run.log and the error above.
echo Python 3.12 is required by this launcher. See README.md for manual execution.
pause
exit /b 1
