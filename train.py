import librosa
import numpy as np
import os
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import joblib
from sklearn.preprocessing import StandardScaler

# 🎧 Feature extraction
def extract_features(audio, sr):
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40).T, axis=0)
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)
    contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr).T, axis=0)
    return np.hstack([mfcc, chroma, contrast])

X = []
y = []

# 🔁 NORMAL LABELS (IMPORTANT)
for label, folder in enumerate(["real", "fake"]):
    path = f"dataset/{folder}"

    for file in os.listdir(path):
        if not file.endswith(".wav"):
            continue

        file_path = os.path.join(path, file)

        try:
            audio, sr = librosa.load(file_path, sr=16000)

            features = extract_features(audio, sr)

            X.append(features)
            y.append(label)

        except Exception as e:
            print(f"Skipping: {file} | {e}")

X = np.array(X)
y = np.array(y)

print("Dataset shape:", X.shape)

# 🟢 NORMALIZATION (VERY IMPORTANT)
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Save scaler
os.makedirs("model", exist_ok=True)
joblib.dump(scaler, "model/scaler.pkl")

# 🧠 SIMPLE MODEL (WORKS BETTER)
model = Sequential([
    Dense(64, activation='relu', input_shape=(59,)),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# 🚀 TRAIN
model.fit(X, y, epochs=40, batch_size=8)

# 💾 SAVE
model.save("model/model.h5")

print("✅ Model trained and saved!")