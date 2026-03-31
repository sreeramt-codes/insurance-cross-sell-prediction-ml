import kagglehub
import shutil
import os

# Download latest version
path = kagglehub.dataset_download("anmolkumar/health-insurance-cross-sell-prediction")
print("Downloaded to:", path)

# Copy all files to ./kaggle/ relative to this script
dest = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle")
os.makedirs(dest, exist_ok=True)
for f in os.listdir(path):
    shutil.copy2(os.path.join(path, f), dest)
    print(f"Copied: {f} -> {dest}")

print("Done.")