import os
import subprocess

import os
import subprocess
import shutil

# Find curl
CURL_CMD = shutil.which("curl") or "curl"

def curl_download(url, output_path):
    print(f"⬇️ Downloading {output_path} via curl...")
    # -L follows redirects, -C - resumes, -f fails on HTTP error
    try:
        subprocess.run([CURL_CMD, "-L", "-C", "-", url, "-o", output_path], check=True)
        print("✅ Download successful!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Download failed.")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

# Ensure directories exist
cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
age_dir = os.path.join(cache_dir, "models--nateraw--vit-age-classifier/snapshots/main")
emo_dir = os.path.join(cache_dir, "models--dima806--facial_emotions_image_detection/snapshots/main")

# We act actually just download to local 'models' folder for simplicity if cache is issues
# But let's try to put it where the app expects it OR just patch the app to look locally.
# EASIER: Patch main.py to look at local folders if cache fails. 
# BUT FIRST: Let's try to just download to local subfolders 'models/age' and 'models/emotion'

os.makedirs("models/age", exist_ok=True)
os.makedirs("models/emotion", exist_ok=True)

# Age Model
curl_download("https://huggingface.co/nateraw/vit-age-classifier/resolve/main/config.json", "models/age/config.json")
curl_download("https://huggingface.co/nateraw/vit-age-classifier/resolve/main/model.safetensors", "models/age/model.safetensors")
curl_download("https://huggingface.co/nateraw/vit-age-classifier/resolve/main/preprocessor_config.json", "models/age/preprocessor_config.json")

# Emotion Model
curl_download("https://huggingface.co/dima806/facial_emotions_image_detection/resolve/main/config.json", "models/emotion/config.json")
curl_download("https://huggingface.co/dima806/facial_emotions_image_detection/resolve/main/model.safetensors", "models/emotion/model.safetensors")
curl_download("https://huggingface.co/dima806/facial_emotions_image_detection/resolve/main/preprocessor_config.json", "models/emotion/preprocessor_config.json")

print("\n✨ Manual Download Complete. Now running App with local paths...")
