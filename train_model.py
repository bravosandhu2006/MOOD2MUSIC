import os
import numpy as np
import librosa
import tensorflow as tf
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


# ============================================================
# SETTINGS
# ============================================================

DATASET_PATH = "dataset"

MODEL_FILE = "mood_model.h5"
ENCODER_FILE = "label_encoder.pkl"

SAMPLE_RATE = 22050
DURATION = 3
N_MFCC = 40


# ============================================================
# RAVDESS EMOTION MAPPING
# ============================================================

# RAVDESS emotion codes:
#
# 01 = Neutral
# 02 = Calm
# 03 = Happy
# 04 = Sad
# 05 = Angry
# 06 = Fearful
# 07 = Disgust
# 08 = Surprised
#
# We are using the four moods that directly match
# our MOOD2MUSIC recommendation system.

EMOTION_MAP = {
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry"
}


# ============================================================
# EXTRACT MFCC FEATURES
# ============================================================

def extract_features(file_path):

    try:

        y, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            duration=DURATION,
            offset=0.0
        )

        # Ignore empty files
        if len(y) == 0:
            return None

        # Make every audio exactly 3 seconds
        required_length = SAMPLE_RATE * DURATION

        if len(y) < required_length:

            y = np.pad(
                y,
                (0, required_length - len(y))
            )

        else:

            y = y[:required_length]

        # MFCC
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=N_MFCC
        )

        # Same feature format used by app.py
        mfcc_scaled = np.mean(
            mfcc.T,
            axis=0
        )

        return mfcc_scaled

    except Exception as e:

        print("Error processing:", file_path)
        print(e)

        return None


# ============================================================
# LOAD DATASET
# ============================================================

print()
print("=" * 60)
print("🎤 MOOD2MUSIC AI MODEL TRAINING")
print("=" * 60)
print()

X = []
y = []

file_count = 0


print("Searching dataset...")
print()


# Go through Actor_01, Actor_02, etc.
for actor_folder in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(
        DATASET_PATH,
        actor_folder
    )

    if not os.path.isdir(actor_path):
        continue

    print("Processing:", actor_folder)

    for filename in os.listdir(actor_path):

        # Only WAV files
        if not filename.lower().endswith(".wav"):
            continue

        file_path = os.path.join(
            actor_path,
            filename
        )

        # RAVDESS filename example:
        #
        # 03-01-05-01-02-01-12.wav
        #
        # The third number represents emotion.
        parts = filename.split("-")

        if len(parts) < 3:
            continue

        emotion_code = parts[2]

        # Only use our selected emotions
        if emotion_code not in EMOTION_MAP:
            continue

        emotion = EMOTION_MAP[emotion_code]

        features = extract_features(file_path)

        if features is not None:

            X.append(features)
            y.append(emotion)

            file_count += 1


# ============================================================
# CHECK DATA
# ============================================================

print()
print("=" * 60)
print("DATASET LOADING COMPLETE")
print("=" * 60)

print("Total audio files used:", file_count)

if len(X) == 0:

    print()
    print("ERROR: No audio files were found.")
    print()
    print("Check that your structure is:")
    print("MOOD2MUSIC")
    print(" └── dataset")
    print("      ├── Actor_01")
    print("      ├── Actor_02")
    print("      └── ...")
    print()

    raise SystemExit


X = np.array(X)
y = np.array(y)


print()
print("Feature shape:", X.shape)

print()
print("Emotion distribution:")

unique, counts = np.unique(
    y,
    return_counts=True
)

for emotion, count in zip(unique, counts):

    print(
        f"{emotion}: {count} files"
    )


# ============================================================
# ENCODE LABELS
# ============================================================

label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)


print()
print("Emotion classes:")

for index, emotion in enumerate(
    label_encoder.classes_
):

    print(
        index,
        "->",
        emotion
    )


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)


print()
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# BUILD NEURAL NETWORK
# ============================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(
        shape=(N_MFCC,)
    ),

    tf.keras.layers.Dense(
        256,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dropout(0.3),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        len(label_encoder.classes_),
        activation="softmax"
    )

])


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    optimizer="adam",

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)


print()
print("=" * 60)
print("MODEL CREATED")
print("=" * 60)

model.summary()


# ============================================================
# TRAIN MODEL
# ============================================================

print()
print("=" * 60)
print("STARTING TRAINING")
print("=" * 60)
print()

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_test,
        y_test
    ),

    epochs=40,

    batch_size=32,

    verbose=1
)


# ============================================================
# EVALUATE MODEL
# ============================================================

print()
print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print()
print(
    f"Test Accuracy: {accuracy * 100:.2f}%"
)

print(
    f"Test Loss: {loss:.4f}"
)


# ============================================================
# SAVE MODEL
# ============================================================

model.save(
    MODEL_FILE
)

print()
print("✅ Model saved as:")
print(MODEL_FILE)


# ============================================================
# SAVE LABEL ENCODER
# ============================================================

with open(
    ENCODER_FILE,
    "wb"
) as f:

    pickle.dump(
        label_encoder,
        f
    )


print()
print("✅ Label encoder saved as:")
print(ENCODER_FILE)


# ============================================================
# FINAL MESSAGE
# ============================================================

print()
print("=" * 60)
print("🎉 TRAINING COMPLETE!")
print("=" * 60)

print()
print("Created files:")

print("1.", MODEL_FILE)
print("2.", ENCODER_FILE)

print()
print("Your MOOD2MUSIC voice AI is ready.")
print()