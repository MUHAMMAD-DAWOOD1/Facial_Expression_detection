import os
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
from huggingface_hub import hf_hub_download

import time

def download_file_with_retry(repo_id, filename, retries=10, delay=5):
    for i in range(retries):
        try:
            print(f"   - {filename} (Attempt {i+1}/{retries})...", end=" ", flush=True)
            hf_hub_download(repo_id=repo_id, filename=filename, force_download=False, resume_download=True)
            print(f"✅")
            return True
        except Exception as e:
            print(f"⚠️ Failed: {e}")
            if "401" in str(e): # Auth error, skip
                print("   ⚠️ Auth error (likely private model or bad token), skipping.")
                return False
            print(f"   ⏳ Retrying in {delay}s...")
            time.sleep(delay)
    print(f"❌ Failed to download {filename} after {retries} attempts.")
    return False

def download_model_files(repo_id, files):
    print(f"\n⬇️ Downloading {repo_id}...")
    for filename in files:
        success = download_file_with_retry(repo_id, filename)
        if not success and filename == "model.safetensors":
             print(f"⚠️ Safetensors failed, trying pytorch_model.bin...")
             download_file_with_retry(repo_id, "pytorch_model.bin")

# 1. Age Model (Top accuracy)
age_files = ["config.json", "model.safetensors", "preprocessor_config.json"]
download_model_files("nateraw/vit-age-classifier", age_files)

# 2. Emotion Model (7 emotional states, high accuracy)
emotion_files = ["config.json", "model.safetensors", "preprocessor_config.json"]
download_model_files("dima806/facial_emotions_image_detection", emotion_files)

print("\n✨ Models ready! Starting App...")

# Run the main app immediately after download
import os
os.system("python main.py")
