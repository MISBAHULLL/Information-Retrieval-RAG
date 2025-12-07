#!/usr/bin/env python3
"""Test loading local model"""

import sys
import os

print("Testing local model loading...")
print("=" * 50)

model_path = "models/flan-t5-small"

# Check files
print(f"\n[1] Checking directory: {model_path}")
if not os.path.exists(model_path):
    print(f"[ERROR] Directory not found: {model_path}")
    sys.exit(1)

files = os.listdir(model_path)
print(f"[OK] Found {len(files)} files")

# Try loading with AutoTokenizer (more robust)
print("\n[2] Testing with AutoTokenizer...")
try:
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    print("[OK] AutoTokenizer loaded")
except Exception as e:
    print(f"[FAILED] {e}")

# Try loading with T5Tokenizer
print("\n[3] Testing with T5Tokenizer...")
try:
    from transformers import T5Tokenizer
    tokenizer = T5Tokenizer.from_pretrained(model_path, local_files_only=True, legacy=False)
    print("[OK] T5Tokenizer loaded")
except Exception as e:
    print(f"[FAILED] {e}")

# Try loading model
print("\n[4] Testing model loading...")
try:
    from transformers import AutoModelForSeq2SeqLM
    import torch
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_path, 
        local_files_only=True,
        low_cpu_mem_usage=True
    )
    print("[OK] Model loaded")
    
    # Test generation
    print("\n[5] Testing generation...")
    inputs = tokenizer("What is AI?", return_tensors="pt")
    outputs = model.generate(inputs.input_ids, max_length=50)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"[OK] Answer: {answer}")
    
    print("\n" + "=" * 50)
    print("[SUCCESS] All tests passed!")
    
except Exception as e:
    print(f"[FAILED] {e}")
    import traceback
    traceback.print_exc()
