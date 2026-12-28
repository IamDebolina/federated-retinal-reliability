@echo off
rem Starts the dashboard on Windows. Put dashboard_bundle.zip next to this file first.
cd /d "%~dp0"
if not exist outputs\final_model.pt (
  if not exist dashboard_bundle.zip (
    echo Copy dashboard_bundle.zip from Google Drive into this folder:
    echo   %cd%
    pause
    exit /b 1
  )
  if not exist outputs mkdir outputs
  tar -xf dashboard_bundle.zip -C outputs || goto failed
)
if not exist .venv\Scripts\python.exe (
  echo Setting up Python. The first time takes several minutes.
  py -3 -m venv .venv || goto failed
)
if not exist .venv\installed.txt (
  .venv\Scripts\python -m pip install -r requirements-app.txt || goto failed
  echo done> .venv\installed.txt
)
.venv\Scripts\python -m streamlit run dashboard\app.py --server.address 127.0.0.1
goto :eof
:failed
echo Something went wrong. Copy the text above and send it to Claude.
pause
exit /b 1
