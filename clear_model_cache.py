import shutil
import os
from pathlib import Path

cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--flan-t5-small"

if cache_dir.exists():
    print(f"Removing corrupted cache: {cache_dir}")
    shutil.rmtree(cache_dir)
    print("Cache cleared! Run main.py again to re-download.")
else:
    print("No cache found.")
