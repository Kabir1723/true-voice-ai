from flask import Flask, render_template, request
import librosa
import numpy as np
from tensorflow.keras.models import load_model
from pydub import AudioSegment
import os
import joblib

app = Flask(__name__)

# 🔥 Load model + scaler
model = load_model("model/model.h5")
scaler = joblib.load("model/scaler.pkl")


# 🎧 Feature Extraction
def extract_features(file_path):
    audio, sr = librosa.load(file_path, sr=16000)

    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr).T, axis=0)

    return np.hstack([mfcc, chroma, contrast])


# 🏠 HOME PAGE
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None

    if request.method == "POST":
        file = request.files["file"]

        input_path = "temp_input"
        file.save(input_path)

        try:
            # 🔄 Convert any audio → WAV
            audio = AudioSegment.from_file(input_path)
            audio.export("converted.wav", format="wav")

            # 🎧 Extract features
            features = extract_features("converted.wav")

            # 🔥 APPLY SCALING (VERY IMPORTANT)
            features = scaler.transform([features])[0]

            # 🤖 Prediction
            prediction = model.predict(np.array([features]))[0][0]
            print("Prediction:", prediction)

            # 🎯 FINAL LOGIC
            if prediction > 0.6:
                result = "🚨 FAKE VOICE DETECTED"
                confidence = round(prediction * 100, 2)
            else:
                result = "✅ REAL VOICE"
                confidence = round((1 - prediction) * 100, 2)

        except Exception as e:
            result = "❌ Error processing file"
            print("Error:", e)

        # 🧹 Cleanup
        if os.path.exists(input_path):
            os.remove(input_path)
        if os.path.exists("converted.wav"):
            os.remove("converted.wav")

    return render_template("index.html", result=result, confidence=confidence)


# 📊 DASHBOARD
@app.route('/dashboard')
def dashboard():
    return render_template('dashboard.html')


# ⚡ REAL-TIME API (for dashboard)
@app.route('/predict_api', methods=['POST'])
def predict_api():
    file = request.files['file']

    input_path = "temp_input"
    file.save(input_path)

    try:
        audio = AudioSegment.from_file(input_path)
        audio.export("converted.wav", format="wav")

        features = extract_features("converted.wav")

        # 🔥 APPLY SCALING HERE ALSO
        features = scaler.transform([features])[0]

        prediction = model.predict(np.array([features]))[0][0]

        return {
            "prediction": float(prediction)
        }

    except Exception as e:
        print("API Error:", e)
        return {"prediction": 0.0}

    finally:
        if os.path.exists(input_path):
            os.remove(input_path)
        if os.path.exists("converted.wav"):
            os.remove("converted.wav")


if __name__ == "__main__":
    app.run(debug=True)