# 🎧 VoiceGuard AI — Deepfake Voice Detection System

> ⚡ Detect AI-generated voices in real-time using Machine Learning

---

## 🚀 Overview

**VoiceGuard AI** is an intelligent web-based system that analyzes audio and determines whether a voice is **REAL 🟢 or AI-GENERATED 🔴**.

It uses advanced **audio feature extraction + neural networks** to detect deepfake voices with high accuracy.

---

## ✨ Features

* 🎯 Real-time voice analysis
* 🎧 Supports multiple audio formats (MP3, WAV, etc.)
* 🤖 AI-based prediction (Deep Learning model)
* 📊 Interactive dashboard UI
* ⚡ Fast & lightweight
* 🌐 Web-based interface (Flask)

---

## 🧠 Tech Stack

* **Frontend:** HTML, CSS, JavaScript
* **Backend:** Flask (Python)
* **ML Model:** TensorFlow / Keras
* **Audio Processing:** Librosa, PyDub
* **Deployment:** GitHub + Render

---

## 📂 Project Structure

```
voice_project/
│
├── app.py                # Main Flask app
├── train.py              # Model training script
├── requirements.txt      # Dependencies
├── Procfile              # Deployment config
│
├── model/
│   ├── model.h5          # Trained model
│   └── scaler.pkl        # Feature scaler
│
├── templates/
│   ├── index.html
│   └── dashboard.html
│
├── static/
├── dataset/
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone Repository

```
git clone https://github.com/Kabir1723/voiceguard-ai.git
cd voiceguard-ai
```

---

### 2️⃣ Install Dependencies

```
pip install -r requirements.txt
```

---

### 3️⃣ Install FFmpeg (IMPORTANT)

Download FFmpeg and set path in `app.py`:

```
AudioSegment.converter = r"C:\path\to\ffmpeg\bin\ffmpeg.exe"
```

---

### 4️⃣ Run Application

```
python app.py
```

---

### 5️⃣ Open in Browser

```
http://127.0.0.1:5000
```

Dashboard:

```
http://127.0.0.1:5000/dashboard
```

---

## 🧪 How It Works

1. Upload audio file
2. Audio is converted to WAV
3. Features extracted (MFCC, Chroma, Spectral Contrast)
4. Features normalized using scaler
5. Neural network predicts REAL / FAKE

---

## 📊 Model Details

* Input Features: 59-dimensional vector
* Architecture:

  * Dense(64)
  * Dense(32)
  * Dense(1 - Sigmoid)
* Loss: Binary Crossentropy
* Optimizer: Adam

---

## ⚠️ Limitations

* Accuracy depends on dataset quality
* May misclassify unseen voice styles
* Requires proper FFmpeg setup

---

## 🚀 Future Improvements

* 🎤 Live microphone detection
* 📈 Confidence graphs
* 🧠 Advanced models (CNN / LSTM)
* 🌍 Cloud deployment API
* 🔐 Voice authentication system

---

## 👨‍💻 Author

**Kabir (Kay-B)**
🎯 AI + Cybersecurity Enthusiast

---

## ⭐ Support

If you like this project:

👉 Star ⭐ the repository
👉 Share with others

---

## ⚡ Tagline

> “Not all voices are real — VoiceGuard AI makes sure you know.”
