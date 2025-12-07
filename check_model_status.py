#!/usr/bin/env python3
"""Check if model is fully downloaded"""

import os
from pathlib import Path

cache_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--google--flan-t5-small"

print("Checking Flan-T5-small model status...")
print("=" * 50)

if not cache_dir.exists():
    print("Status: NOT DOWNLOADED")
    print("Model needs to be downloaded (~300MB)")
    exit(0)

print(f"Cache directory: {cache_dir}")
print()

# Check for required files
required_files = [
    "config.json",
    "generation_config.json", 
    "pytorch_model.bin",
    "tokenizer.json",
    "spiece.model"
]

snapshots_dir = cache_dir / "snapshots"
if snapshots_dir.exists():
    snapshot_dirs = list(snapshots_dir.iterdir())
    if snapshot_dirs:
        latest_snapshot = snapshot_dirs[0]
        print(f"Snapshot: {latest_snapshot.name}")
        print()
        
        missing = []
        present = []
        
        for file in required_files:
            file_path = latest_snapshot / file
            if file_path.exists():
                size = file_path.stat().st_size / (1024*1024)  # MB
                present.append(f"  [OK] {file} ({size:.1f} MB)")
            else:
                missing.append(f"  [MISSING] {file}")
        
        print("Files present:")
        for p in present:
            print(p)
        
        if missing:
            print("\nFiles missing:")
            for m in missing:
                print(m)
            print("\nStatus: INCOMPLETE - Run main.py to complete download")
        else:
            print("\nStatus: COMPLETE - Model is ready to use")
    else:
        print("Status: INCOMPLETE - No snapshots found")
else:
    print("Status: INCOMPLETE - No snapshots directory")

# Check for .no_exist folder (indicates incomplete download)
no_exist = cache_dir / ".no_exist"
if no_exist.exists():
    print("\n[WARNING] Found .no_exist folder - previous download was interrupted")
    print("Recommendation: Run clear_model_cache.py then main.py")
