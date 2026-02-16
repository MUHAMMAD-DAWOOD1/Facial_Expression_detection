# 🎭 Real-Time Facial Expression Detection System

A high-accuracy, real-time emotion detection system powered by Vision Transformer (ViT) deep learning models. This application uses your webcam to analyze facial expressions and identify emotions with confidence scores in real-time.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![Transformers](https://img.shields.io/badge/Transformers-5.x-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## ✨ Features

- **🎯 Maximum Accuracy**: Uses the state-of-the-art `dima806/facial_emotions_image_detection` Vision Transformer model
- **⚡ Real-Time Processing**: Multi-threaded architecture ensures smooth video feed while running AI inference
- **😊 7 Emotion Classes**: Detects Happy, Sad, Angry, Surprised, Scared, Calm, and Disgusted
- **📊 Confidence Scores**: Displays prediction confidence percentage for transparency
- **🚀 Optimized Performance**: Local model caching for instant startup after first run
- **🔧 Easy Setup**: Simple virtual environment setup with automated dependency management

## 🎭 Detected Emotions

| Emotion | Emoji | Description |
|---------|-------|-------------|
| Happy | 😊 | Excited/Happy |
| Sad | 😢 | Sad/Crying |
| Angry | 😡 | Angry |
| Surprise | 😲 | Shocked/Surprised |
| Fear | 😨 | Scared |
| Neutral | 😐 | Calm |
| Disgust | 🤢 | Disgusted |

## 📋 Requirements

- Python 3.8 or higher
- Webcam (built-in or external)
- Windows/Linux/macOS
- Internet connection (for initial model download only)

## 🚀 Quick Start

### 1. Clone the Repository
```bash
git clone https://github.com/MUHAMMAD-DAWOOD1/Facial_Expression_detection.git
cd Facial_Expression_detection
```

### 2. Create Virtual Environment
```bash
python -m venv venv
```

### 3. Activate Virtual Environment
**Windows:**
```bash
venv\Scripts\activate
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```

### 5. Download the Emotion Detection Model
Run this script to download the AI model (343 MB, one-time download):
```bash
python download_manual.py
```

### 6. Run the Application
```bash
python main.py
```

### 7. Exit
Press **'q'** to quit the application

## 🛠️ Technical Details

### Architecture
- **Model**: `dima806/facial_emotions_image_detection` (Vision Transformer)
- **Face Detection**: OpenCV Haar Cascade Classifier
- **Framework**: Hugging Face Transformers
- **Model Size**: 343 MB (cached locally after first download)
- **Inference**: Multi-threaded processing for real-time performance

### Performance
- ✅ Real-time inference on CPU
- ✅ Multi-threaded processing prevents video lag
- ✅ Instant model loading after initial setup
- ✅ Confidence score display for each prediction

## 📁 Project Structure

```
Facial_Expression_detection/
├── main.py                    # Main application entry point
├── download_manual.py         # Model download utility
├── requirements.txt           # Python dependencies
├── models/                    # Local model storage (created after download)
│   └── emotion/
│       ├── config.json
│       ├── model.safetensors
│       └── preprocessor_config.json
├── models/                    # Model helper modules
│   ├── emotion_model.py
│   └── age_model.py
└── utils/                     # Utility functions
    └── face_detector.py
```

## 🎥 How It Works

1. **Face Detection**: OpenCV's Haar Cascade detects faces in the webcam feed
2. **Preprocessing**: Detected faces are cropped and converted to PIL format
3. **Emotion Recognition**: The Vision Transformer model analyzes the facial expression
4. **Display**: Results are overlaid on the video feed with emotion label and confidence score

## 🔧 Troubleshooting

### Model Download Issues
If the automatic download fails, the script will retry automatically. If issues persist:
- Check your internet connection
- Ensure you have ~500MB free disk space
- Try running `download_manual.py` again

### Camera Not Working
- Ensure your webcam is connected and not being used by another application
- Check camera permissions in your OS settings
- Try changing the camera index in `main.py` (line 13): `cv2.VideoCapture(0)` → `cv2.VideoCapture(1)`

### Slow Performance
- The first run loads the model into memory (takes ~5-10 seconds)
- Subsequent predictions are real-time
- For better performance, close other applications using your camera

## 📊 Model Information

This project uses the **dima806/facial_emotions_image_detection** model from Hugging Face:
- **Type**: Vision Transformer (ViT)
- **Training**: Fine-tuned on facial expression datasets
- **Accuracy**: State-of-the-art performance on emotion recognition
- **Classes**: 7 emotion categories

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Model**: [dima806/facial_emotions_image_detection](https://huggingface.co/dima806/facial_emotions_image_detection)
- **Framework**: [Hugging Face Transformers](https://huggingface.co/transformers/)
- **Computer Vision**: [OpenCV](https://opencv.org/)

## 📧 Contact

**Muhammad Dawood**
- GitHub: [@MUHAMMAD-DAWOOD1](https://github.com/MUHAMMAD-DAWOOD1)

---

⭐ If you found this project helpful, please consider giving it a star!