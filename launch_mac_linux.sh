#!/usr/bin/env bash
# Run:  bash launch_mac_linux.sh   (first run creates a private Python environment and installs everything)
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
    echo "Creating Python environment (first run only) ..."
    python3 -m venv .venv || exit 1
fi
source .venv/bin/activate
python -c "import jupyterlab, skimage, ipywidgets, tifffile, joblib, imageio, imageio_ffmpeg, PIL" 2>/dev/null || {
    echo "Installing requirements (first run only, needs internet) ..."
    python -m pip install --upgrade pip && python -m pip install -r requirements.txt || exit 1
}
exec jupyter lab notebooks/00_home.ipynb
