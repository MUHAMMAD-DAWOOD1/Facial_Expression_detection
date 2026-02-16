from huggingface_hub import snapshot_download

# Explicitly download the two models we need
try:
    print("Downloading Age Classifier model...")
    snapshot_download(repo_id="nateraw/vit-age-classifier", resume_download=True)
    print("✅ Age Classifier downloaded successfully!")

    print("\nDownloading Emotion Detection model...")
    snapshot_download(repo_id="dima806/facial_emotions_image_detection", resume_download=True)
    print("✅ Emotion Detection model downloaded successfully!")
    
    print("\nALL MODELS READY! You can now run main.py without waiting.")
    
except Exception as e:
    print(f"\n❌ Error during download: {e}")
