@echo off
REM Double-click to start. First run creates a private Python environment and installs everything.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment ^(first run only^) ...
    py -3 -m venv .venv || python -m venv .venv
)
call ".venv\Scripts\activate.bat"
python -c "import jupyterlab, skimage, ipywidgets, tifffile, joblib, imageio, imageio_ffmpeg, PIL" 2>nul || (
    echo Installing requirements ^(first run only, needs internet^) ...
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt
)
jupyter lab notebooks/00_home.ipynb
pause
