@echo off
echo Fixing dependency conflicts...
echo.

pip install --upgrade sentence-transformers
pip install --upgrade huggingface_hub

echo.
echo Done! Try running main.py again.
pause
