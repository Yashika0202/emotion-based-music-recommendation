import time
import urllib.parse
import webbrowser
from collections import Counter

import cv2
import numpy as np
import pandas as pd
from deepface import DeepFace
from sklearn.metrics.pairwise import cosine_similarity

# =========================================================
# 1. SAFE SYSTEM CONFIGURATION (CPU-FRIENDLY & NO POPUPS)
# =========================================================
OPEN_BROWSER_TABS = False    # False = prints clickable YouTube links in terminal without hijacking Chrome
FRAME_BUFFER_SIZE = 6        # Smoothing window for majority voting
ANALYSIS_INTERVAL = 1.5      # Seconds between DeepFace scans (prevents CPU/HDD freeze)
PLAYBACK_COOLDOWN = 25.0     # Minimum seconds between recommendation updates

# =========================================================
# 2. CURATED HINDI & ENGLISH SONG DATABASE (RUSSELL'S MODEL)
# =========================================================
music_database = {
    "song_title": [
        # Hindi Tracks
        "Gallan Goodiyaan", "Senorita", "Tum Se Hi",
        "Agar Tum Sath Ho", "Apna Bana Le", "Sadda Haq",
        "Kun Faya Kun", "Ilahi", "Apna Time Aayega",
        # English Tracks
        "Walking on Sunshine", "Uptown Funk", "Perfect",
        "Fix You", "Believer", "Eye of the Tiger",
        "Weightless", "Counting Stars", "Levitating"
    ],
    "artist": [
        "Shankar Mahadevan", "Farhan Akhtar", "Mohit Chauhan",
        "Arijit Singh", "Arijit Singh", "Mohit Chauhan",
        "A.R. Rahman", "Arijit Singh", "Ranveer Singh",
        "Katrina & The Waves", "Mark Ronson", "Ed Sheeran",
        "Coldplay", "Imagine Dragons", "Survivor",
        "Marconi Union", "OneRepublic", "Dua Lipa"
    ],
    "language": [
        "Hindi", "Hindi", "Hindi", "Hindi", "Hindi", "Hindi", "Hindi", "Hindi", "Hindi",
        "English", "English", "English", "English", "English", "English", "English", "English", "English"
    ],
    "genre": [
        "Bollywood Dance", "Pop Acoustic", "Romantic",
        "Sad Acoustic", "Melodious", "Hard Rock",
        "Sufi", "Travel Pop", "Desi Hip-Hop",
        "Pop", "Funk Pop", "Acoustic Pop",
        "Alternative Rock", "Pop Rock", "Hard Rock",
        "Ambient", "Pop Rock", "Nu-Disco"
    ],
    "valence": [
        0.92, 0.88, 0.70, 0.15, 0.65, 0.25, 0.55, 0.85, 0.75,
        0.88, 0.95, 0.60, 0.18, 0.22, 0.25, 0.52, 0.80, 0.90
    ],
    "energy": [
        0.95, 0.80, 0.45, 0.20, 0.35, 0.92, 0.30, 0.85, 0.88,
        0.82, 0.89, 0.30, 0.25, 0.88, 0.94, 0.22, 0.85, 0.88
    ]
}

df_music = pd.DataFrame(music_database)

# Russell's Circumplex Model: Discrete Emotion -> (Valence, Energy)
EMOTION_AFFECT_MAP = {
    "happy":    {"valence": 0.88, "energy": 0.85},
    "sad":      {"valence": 0.15, "energy": 0.20},
    "angry":    {"valence": 0.22, "energy": 0.92},
    "neutral":  {"valence": 0.52, "energy": 0.32},
    "surprise": {"valence": 0.78, "energy": 0.86}
}

# =========================================================
# 3. RECOMMENDATION & SAFE TERMINAL LINK OUTPUT
# =========================================================
def recommend_music(detected_emotion):
    target = EMOTION_AFFECT_MAP.get(detected_emotion, {"valence": 0.50, "energy": 0.50})
    target_vec = np.array([[target["valence"], target["energy"]]])
    song_vecs = df_music[["valence", "energy"]].values

    similarities = cosine_similarity(target_vec, song_vecs)[0]
    best_idx = int(np.argmax(similarities))
    row = df_music.iloc[best_idx]

    return {
        "title": row["song_title"],
        "artist": row["artist"],
        "language": row["language"],
        "genre": row["genre"],
        "similarity": round(float(similarities[best_idx]) * 100, 1)
    }

def output_recommendation(song, mood):
    title = song["title"]
    artist = song["artist"]
    search_query = urllib.parse.quote(f"{title} {artist} official audio")
    yt_url = f"https://www.youtube.com/results?search_query={search_query}"

    print(f"[{mood.upper()}] {title} ({song['language']}) — {artist} | Match: {song['similarity']}%")
    print(f"   -> Listen (Ctrl+Click): {yt_url}\n")

    if OPEN_BROWSER_TABS:
        webbrowser.open(yt_url)

# =========================================================
# 4. MAIN REAL-TIME WEBCAM LOOP (WINDOWS DIRECTSHOW FIX)
# =========================================================
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
time.sleep(1.0)  # Allow webcam sensor to warm up

emotion_history = []
current_emotion = "Detecting..."
current_song = None
last_inference_time = 0.0
last_output_time = 0.0
failed_frames = 0

WINDOW_NAME = "Affective Music Recommendation System"

print("\n========================================================")
print(" Real-Time Emotion-Aware Music System Running")
print(" Click camera window and press 'Q' or 'ESC' to exit")
print("========================================================\n")

while True:
    ret, frame = cap.read()
    if not ret:
        failed_frames += 1
        if failed_frames > 15:
            print("[Camera Error] Unable to read from webcam. Close any other app using the camera.")
            break
        time.sleep(0.1)
        continue
    failed_frames = 0

    frame = cv2.flip(frame, 1)
    now = time.time()

    if now - last_inference_time >= ANALYSIS_INTERVAL:
        last_inference_time = now
        try:
            analysis = DeepFace.analyze(
                frame,
                actions=["emotion"],
                enforce_detection=False,
                detector_backend="opencv"
            )
            raw_emotion = analysis[0]["dominant_emotion"]
            if raw_emotion in ["fear", "disgust"]:
                raw_emotion = "angry"

            emotion_history.append(raw_emotion)
            if len(emotion_history) > FRAME_BUFFER_SIZE:
                emotion_history.pop(0)

            if len(emotion_history) >= 3:
                smoothed_emotion = Counter(emotion_history).most_common(1)[0][0]
                if smoothed_emotion != current_emotion:
                    current_emotion = smoothed_emotion
                    current_song = recommend_music(current_emotion)

                    if now - last_output_time >= PLAYBACK_COOLDOWN:
                        last_output_time = now
                        output_recommendation(current_song, current_emotion)
        except Exception as e:
            print(f"[Analysis Warning] {e}")

    # Render HUD Overlay
    cv2.rectangle(frame, (0, 0), (640, 125), (20, 20, 20), -1)
    cv2.putText(frame, f"Mood: {current_emotion.upper()}", (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    if current_song:
        track_line = f"Song: {current_song['title']} ({current_song['language']}) - {current_song['artist']}"
        meta_line = f"Genre: {current_song['genre']} | Match: {current_song['similarity']}%"
        cv2.putText(frame, track_line, (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(frame, meta_line, (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
    else:
        cv2.putText(frame, "Calibrating facial expression...", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

    cv2.putText(frame, "Click this window & press 'Q', 'ESC', or 'X' to exit", (20, 118),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 255), 1)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key in [ord("q"), ord("Q"), 27] or cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
        break

cap.release()
cv2.destroyAllWindows()
print("System closed cleanly.")