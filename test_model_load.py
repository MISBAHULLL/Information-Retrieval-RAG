#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test script to isolate model loading issues"""

import sys
import traceback
import os

# Fix encoding for Windows
if sys.platform == 'win32':
    os.system('')  # Enable ANSI escape codes

print("Testing Flan-T5 model loading...")
print("=" * 50)

try:
    print("\n[1] Importing libraries...")
    from transformers import T5Tokenizer, T5ForConditionalGeneration
    import torch
    print("   [OK] Libraries imported")
    
    print("\n[2] Loading tokenizer...")
    tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-small")
    print("   [OK] Tokenizer loaded")
    
    print("\n[3] Loading model (this may take a while)...")
    sys.stdout.flush()
    model = T5ForConditionalGeneration.from_pretrained(
        "google/flan-t5-small",
        low_cpu_mem_usage=True
    )
    print("   [OK] Model loaded")
    
    print("\n[4] Moving to device...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Using device: {device}")
    model.to(device)
    model.eval()
    print("   [OK] Model ready")
    
    print("\n[5] Testing generation...")
    inputs = tokenizer("What is AI?", return_tensors="pt").to(device)
    outputs = model.generate(inputs.input_ids, max_length=50)
    answer = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"   Test answer: {answer}")
    print("   [OK] Generation works")
    
    print("\n" + "=" * 50)
    print("[SUCCESS] ALL TESTS PASSED!")
    print("Your model is working correctly.")
    
except KeyboardInterrupt:
    print("\n\n[WARNING] Interrupted by user")
    sys.exit(1)
    
except Exception as e:
    print(f"\n\n[ERROR] {e}")
    print("\nFull traceback:")
    traceback.print_exc()
    print("\nSuggestions:")
    print("   1. Check your internet connection")
    print("   2. Try: pip install --upgrade transformers torch")
    print("   3. Try: python clear_model_cache.py")
    sys.exit(1)
