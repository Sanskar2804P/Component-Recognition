"""
Step 1: Download the resistor dataset from Kaggle and inspect its structure.

Before running this:
  pip install kagglehub

Auth (pick ONE):
  Option A - Kaggle API token file (recommended):
      Download kaggle.json from https://www.kaggle.com/settings -> API -> "Create New Token"
      Place it at:  ~/.kaggle/kaggle.json   (Linux/Mac)
                    C:\\Users\\<you>\\.kaggle\\kaggle.json  (Windows)

  Option B - Environment variables:
      export KAGGLE_USERNAME=your_username
      export KAGGLE_KEY=your_api_key
"""

import os
import shutil
import kagglehub

# ---- 1. Download latest version of the dataset ----
path = kagglehub.dataset_download("eralpozcan/resistor-dataset")
print("Path to dataset files:", path)

# ---- 2. Inspect what's inside (YOLO datasets usually have images/ + labels/ + data.yaml) ----
print("\nContents:")
for root, dirs, files in os.walk(path):
    level = root.replace(path, "").count(os.sep)
    indent = "  " * level
    print(f"{indent}{os.path.basename(root)}/")
    sub_indent = "  " * (level + 1)
    for f in files[:10]:  # limit output for very large folders
        print(f"{sub_indent}{f}")
    if len(files) > 10:
        print(f"{sub_indent}... ({len(files)} files total)")

# ---- 3. Copy dataset into a local working folder (kagglehub caches it elsewhere) ----
LOCAL_DATA_DIR = os.path.join(os.getcwd(), "dataset")
if not os.path.exists(LOCAL_DATA_DIR):
    shutil.copytree(path, LOCAL_DATA_DIR)
    print(f"\nCopied dataset to: {LOCAL_DATA_DIR}")
else:
    print(f"\nLocal dataset folder already exists at: {LOCAL_DATA_DIR}")

print("\nNext: open the dataset folder, find (or create) data.yaml, "
      "then check class names match resistor values (e.g. '10ohm', '220ohm', ...).")
