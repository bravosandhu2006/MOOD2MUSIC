from flask import Flask, render_template, request
from dotenv import load_dotenv
import os
import subprocess
import tempfile
import pickle

import numpy as np
import librosa
import tensorflow as tf

import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from googleapiclient.discovery import build


# ============================================================
# APP SETUP
# ============================================================
load_dotenv()

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")

print("API key loaded:", YOUTUBE_API_KEY is not None)
app = Flask(__name__)


# ============================================================
# SETTINGS
# ============================================================

# FFmpeg executable
# If FFmpeg is already added to Windows PATH, this is enough.
FFMPEG_PATH = "ffmpeg"


# ============================================================
# LOAD AI MODEL
# ============================================================

model = None
label_encoder = None

MODEL_FILE = "mood_model.h5"
ENCODER_FILE = "label_encoder.pkl"


if os.path.exists(MODEL_FILE):
    try:
        model = tf.keras.models.load_model(MODEL_FILE)
        print("AI mood model loaded successfully.")
    except Exception as e:
        print("Could not load mood_model.h5:")
        print(e)
else:
    print("mood_model.h5 not found yet.")
    print("Voice mood detection will be enabled after the model is created.")


if os.path.exists(ENCODER_FILE):
    try:
        with open(ENCODER_FILE, "rb") as f:
            label_encoder = pickle.load(f)

        print("Label encoder loaded successfully.")

    except Exception as e:
        print("Could not load label_encoder.pkl:")
        print(e)
else:
    print("label_encoder.pkl not found yet.")


# ============================================================
# SPOTIFY SETUP
# ============================================================

# ===============================
# SPOTIFY SETUP
# ===============================

# Spotify Web API requires Premium for this app.
# Spotify is disabled for now.
sp = None

print("Spotify disabled - using YouTube recommendations.")


# ============================================================
# YOUTUBE SETUP
# ============================================================

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY")

youtube = None

if YOUTUBE_API_KEY:

    try:
        youtube = build(
            "youtube",
            "v3",
            developerKey=YOUTUBE_API_KEY
        )

        print("YouTube connected successfully.")

    except Exception as e:
        print("YouTube connection failed:")
        print(e)

else:
    print("YouTube API key not configured yet.")


# ============================================================
# MOOD / LANGUAGE HELPERS
# ============================================================

VALID_MOODS = [
    "happy",
    "sad",
    "angry",
    "jolly",
    "calm"
]

VALID_LANGUAGES = [
    "Hindi",
    "Punjabi",
    "English"
]


def clean_mood(mood):
    """
    Makes sure the selected mood is valid.
    """

    mood = str(mood).lower().strip()

    if mood not in VALID_MOODS:
        mood = "happy"

    return mood


def clean_language(language):
    """
    Makes sure the selected language is valid.
    """

    if language not in VALID_LANGUAGES:
        language = "Hindi"

    return language


# ============================================================
# SPOTIFY SONG RECOMMENDATIONS
# ============================================================

def get_spotify_songs(mood, language="Hindi", depth="medium", limit=5):

    songs = []

    if sp is None:
        return songs

    try:

        query = f"{mood} {language} songs"

        results = sp.search(
            q=query,
            type="track",
            limit=limit
        )

        tracks = results.get("tracks", {}).get("items", [])

        for track in tracks:

            name = track.get("name", "Unknown song")

            artists = track.get("artists", [])

            artist = (
                artists[0].get("name", "Unknown artist")
                if artists
                else "Unknown artist"
            )

            url = track.get("external_urls", {}).get("spotify", "#")

            album_image = ""

            album = track.get("album", {})

            images = album.get("images", [])

            if images:
                album_image = images[0].get("url", "")

            songs.append({
                "title": name,
                "artist": artist,
                "url": url,
                "source": "Spotify",
                "image": album_image
            })

    except Exception as e:

        print("Spotify error:")
        print(e)

    return songs


# ============================================================
# YOUTUBE SONG RECOMMENDATIONS
# ============================================================

def get_youtube_songs(mood, language="Hindi", depth="medium", limit=5):

    songs = []

    if youtube is None:
        return songs

    try:

        query = f"{mood} {language} songs"

        response = youtube.search().list(
            part="snippet",
            q=query,
            type="video",
            maxResults=limit
        ).execute()

        for item in response.get("items", []):

            video_id = item.get("id", {}).get("videoId")

            if not video_id:
                continue

            snippet = item.get("snippet", {})

            title = snippet.get(
                "title",
                "YouTube song"
            )

            channel = snippet.get(
                "channelTitle",
                "YouTube"
            )

            thumbnail = (
                snippet
                .get("thumbnails", {})
                .get("medium", {})
                .get("url", "")
            )

            url = (
                f"https://www.youtube.com/watch?v={video_id}"
            )

            songs.append({
                "title": title,
                "artist": channel,
                "url": url,
                "source": "YouTube",
                "image": thumbnail
            })

    except Exception as e:

        print("YouTube error:")
        print(e)

    return songs


# ============================================================
# GET ALL RECOMMENDATIONS
# ============================================================

def get_all_songs(mood, language, depth="medium"):

    mood = clean_mood(mood)
    language = clean_language(language)

    spotify_songs = get_spotify_songs(
        mood,
        language,
        depth
    )

    youtube_songs = get_youtube_songs(
        mood,
        language,
        depth
    )

    return spotify_songs + youtube_songs


# ============================================================
# VOICE FILE CONVERSION
# ============================================================

def convert_to_wav(input_file, output_file):

    """
    Browser MediaRecorder normally creates WebM/Opus
    or another browser-supported audio format.

    We convert that recording into WAV using FFmpeg.
    """

    command = [
        FFMPEG_PATH,
        "-y",
        "-i",
        input_file,
        "-ar",
        "22050",
        "-ac",
        "1",
        output_file
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    if result.returncode != 0:

        print("FFmpeg error:")
        print(result.stderr)

        raise RuntimeError(
            "FFmpeg could not convert the recorded audio."
        )


# ============================================================
# EXTRACT MFCC FEATURES
# ============================================================

def extract_voice_features(wav_file):

    y, sr = librosa.load(
        wav_file,
        sr=22050,
        duration=3,
        offset=0.0
    )

    # Make sure there is audio
    if len(y) == 0:
        raise ValueError("The recorded audio is empty.")

    # Pad short recordings
    required_length = sr * 3

    if len(y) < required_length:

        y = np.pad(
            y,
            (0, required_length - len(y))
        )

    # Take first 3 seconds
    y = y[:required_length]

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=40
    )

    mfcc_scaled = np.mean(
        mfcc.T,
        axis=0
    ).reshape(1, -1)

    return mfcc_scaled


# ============================================================
# PREDICT MOOD FROM VOICE
# ============================================================

def predict_voice_mood(wav_file):

    if model is None:

        raise RuntimeError(
            "AI model is not available yet. "
            "Please create mood_model.h5 first."
        )

    if label_encoder is None:

        raise RuntimeError(
            "Label encoder is not available yet. "
            "Please create label_encoder.pkl first."
        )

    features = extract_voice_features(wav_file)

    prediction = model.predict(
        features,
        verbose=0
    )

    mood_index = int(
        np.argmax(prediction)
    )

    mood = label_encoder.inverse_transform(
        [mood_index]
    )[0]

    return str(mood).lower()


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def index():

    return render_template(
        "index.html"
    )


# ============================================================
# TEXT MOOD RECOMMENDATION
# ============================================================

@app.route(
    "/recommend_text",
    methods=["POST"]
)
def recommend_text():

    mood = request.form.get(
        "mood",
        "happy"
    )

    language = request.form.get(
        "language",
        "Hindi"
    )

    depth = request.form.get(
        "depth",
        "medium"
    )

    mood = clean_mood(mood)

    language = clean_language(language)

    songs = get_all_songs(
        mood,
        language,
        depth
    )

    return render_template(
        "results.html",
        mood=mood.title(),
        language=language,
        depth=depth.title(),
        songs=songs,
        error=None
    )


# ============================================================
# VOICE MOOD RECOMMENDATION
# ============================================================

@app.route(
    "/recommend_voice",
    methods=["POST"]
)
def recommend_voice():

    uploaded_file = request.files.get("voice")

    language = request.form.get(
        "language",
        "Hindi"
    )

    language = clean_language(language)

    if uploaded_file is None:

        return render_template(
            "results.html",
            mood="Unknown",
            language=language,
            depth="Medium",
            songs=[],
            error="No voice recording was received."
        )

    input_path = None
    wav_path = None

    try:

        # Create temporary files
        input_temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".webm"
        )

        input_path = input_temp.name

        input_temp.close()

        uploaded_file.save(
            input_path
        )

        wav_temp = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".wav"
        )

        wav_path = wav_temp.name

        wav_temp.close()

        # Convert browser audio to WAV
        convert_to_wav(
            input_path,
            wav_path
        )

        # Detect mood
        mood = predict_voice_mood(
            wav_path
        )

        # Get songs
        songs = get_all_songs(
            mood,
            language,
            "medium"
        )

        return render_template(
            "results.html",
            mood=mood.title(),
            language=language,
            depth="Medium",
            songs=songs,
            error=None
        )

    except Exception as e:

        print("VOICE ERROR:")
        print(e)

        return render_template(
            "results.html",
            mood="Could not detect",
            language=language,
            depth="Medium",
            songs=[],
            error=str(e)
        )

    finally:

        # Delete temporary files
        if input_path and os.path.exists(input_path):

            try:
                os.remove(input_path)
            except:
                pass

        if wav_path and os.path.exists(wav_path):

            try:
                os.remove(wav_path)
            except:
                pass


# ============================================================
# RUN APP
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 55)
    print("🎵 MOOD2MUSIC")
    print("=" * 55)
    print("Starting Flask server...")
    print("Open: http://127.0.0.1:5000")
    print("=" * 55)
    print()

    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000
    )