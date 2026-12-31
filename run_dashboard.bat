@echo off
setlocal
title Eye photo check
rem Starts the app on Windows. Put dashboard_bundle.zip next to this file first.
cd /d "%~dp0"
if not exist "dashboard\app.py" goto notunzipped

rem A new bundle replaces the model that was unpacked before.
if not exist "dashboard_bundle.zip" goto checkmodel
echo Unpacking your trained model
if not exist "outputs" mkdir "outputs"
"%SystemRoot%\System32\tar.exe" -xf "dashboard_bundle.zip" -C "outputs"
if errorlevel 1 goto badbundle
move /y "dashboard_bundle.zip" "outputs\dashboard_bundle_used.zip" >nul
:checkmodel
if not exist "outputs\final_model.pt" goto nobundle

rem Python packages go to a short folder, because Windows refuses very long file paths.
set "ENV=%LOCALAPPDATA%\EyePhotoCheck"
if exist "%ENV%\Scripts\python.exe" goto packages
echo Setting up. The first time takes several minutes. Please keep this window open.
py -3 -m venv "%ENV%" 2>nul
if exist "%ENV%\Scripts\python.exe" goto packages
python -m venv "%ENV%"
if not exist "%ENV%\Scripts\python.exe" goto nopython
:packages
fc /b "requirements-app.txt" "%ENV%\installed.txt" >nul 2>nul
if not errorlevel 1 goto start
echo Installing packages. This is a large download, so it can take several minutes.
"%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -r "requirements-app.txt"
if errorlevel 1 goto failed
copy /y "requirements-app.txt" "%ENV%\installed.txt" >nul

:start
echo.
echo The app opens in your browser. If it does not, open http://localhost:8501
echo Keep this window open while you use the app. Close it to stop.
"%ENV%\Scripts\python.exe" -m streamlit run "dashboard\app.py" --server.address localhost
if errorlevel 1 goto failed
goto end

:notunzipped
echo Please unzip the project first: right-click the zip file and choose Extract All.
echo Then open the new folder and double-click run_dashboard.bat there.
goto stop
:nobundle
echo The trained model is missing. Copy dashboard_bundle.zip from Google Drive into this folder:
echo   "%cd%"
goto stop
:badbundle
echo dashboard_bundle.zip could not be opened. Download it from Google Drive again.
goto stop
:nopython
echo Python was not found. Install it from https://www.python.org/downloads/
echo and tick "Add python.exe to PATH". Then double-click this file again.
goto stop
:failed
echo.
echo Something went wrong. Copy the text above and send it to Claude.
:stop
pause
:end
endlocal
