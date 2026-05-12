"""
ISL Healthcare Flask Web Application
=====================================
Detects Indian Sign Language gestures via webcam, maps them to
healthcare terms, speaks BOTH English (pyttsx3) and Hindi (gTTS).

NEW FEATURES:
  - User signup/login with hashed passwords
  - Patient registration with demographics
  - Session gesture history stored to CSV per patient
  - PDF export of session report for medical records
"""

import os, copy, itertools, time, threading, queue, string, warnings, tempfile
from collections import deque
import csv, hashlib, secrets, json
from datetime import datetime
from functools import wraps

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore",
    message=r".*SymbolDatabase.GetPrototype\(\) is deprecated.*",
    category=UserWarning)

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, HandLandmarkerResult,
    HandLandmarksConnections,
)
from mediapipe.tasks.python.vision import drawing_utils as mp_drawing
from mediapipe.tasks.python.vision import drawing_styles as mp_drawing_styles
import numpy as np
import pandas as pd
from flask import (Flask, Response, render_template, jsonify,
                   request, redirect, url_for, session, flash, send_file)
from tensorflow import keras
from healthcare_signs import HEALTHCARE_SIGNS

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)   # session signing key

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR          = os.path.dirname(__file__)
MODEL_PATH        = os.path.join(BASE_DIR, "model.h5")
HAND_MODEL_PATH   = os.path.join(BASE_DIR, "hand_landmarker.task")
DATA_DIR          = os.path.join(BASE_DIR, "data")
USERS_CSV         = os.path.join(DATA_DIR, "users.csv")
PATIENTS_CSV      = os.path.join(DATA_DIR, "patients.csv")
SESSIONS_CSV      = os.path.join(DATA_DIR, "sessions.csv")

PUNE_HOSPITALS = [
    "Jehangir Hospital",
    "Deenanath Mangeshkar Hospital",
    "Apollo Hospitals Pune",
    "Sahyadri Super Speciality Hospital",
    "Manipal Hospitals Baner",
    "Noble Hospitals & Research Centre",
    "Sancheti Hospital",
    "Jupiter Hospital",
    "Inamdar Multispeciality Hospital",
    "Poona Hospital and Research Centre",
]
PUNE_HOSPITAL_LOOKUP = {h.casefold(): h for h in PUNE_HOSPITALS}

os.makedirs(DATA_DIR, exist_ok=True)

# ── CSV helpers ───────────────────────────────────────────────────────────────
USERS_FIELDS    = ["user_id","username","email","password_hash","role",
                   "full_name","hospital","department","created_at"]
PATIENTS_FIELDS = ["patient_id","full_name","age","gender","blood_group",
                   "contact","address","diagnosis","attending_doctor",
                   "registered_by","registered_at"]
SESSIONS_FIELDS = ["session_id","patient_id","user_id","timestamp",
                   "gesture_label","english_word","hindi_word",
                   "sentence_en","sentence_hi","confidence"]

def _ensure_csv(path, fields):
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

def _read_csv(path, fields):
    _ensure_csv(path, fields)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows

def _append_csv(path, fields, row):
    _ensure_csv(path, fields)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writerow(row)

def _write_all_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

# ── Auth helpers ──────────────────────────────────────────────────────────────
def _hash_pw(password):
    return hashlib.sha256(password.encode()).hexdigest()

def _find_user(username=None, email=None):
    users = _read_csv(USERS_CSV, USERS_FIELDS)
    for u in users:
        if username and u["username"] == username:
            return u
        if email and u["email"] == email:
            return u
    return None

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


ADMIN_USERNAME = "Hospital_admin"
ADMIN_PASSWORD = "Admin@123"
ADMIN_USER_ID  = "ADMIN001"


def _normalize_hospital_name(value):
    return " ".join((value or "").split()).casefold()


def _is_allowed_hospital(value):
    return _normalize_hospital_name(value) in PUNE_HOSPITAL_LOOKUP


def _canonical_hospital_name(value):
    return PUNE_HOSPITAL_LOOKUP.get(_normalize_hospital_name(value), "")


def _user_by_id(user_id):
    return next((u for u in _read_csv(USERS_CSV, USERS_FIELDS)
                 if u.get("user_id") == user_id), {})


def _enrich_patients_with_hospital(patients):
    users_by_id = {u["user_id"]: u for u in _read_csv(USERS_CSV, USERS_FIELDS)}
    enriched = []
    for patient in patients:
        item = dict(patient)
        staff = users_by_id.get(patient.get("registered_by"), {})
        item["hospital"] = staff.get("hospital", "")
        item["registered_by_name"] = staff.get("full_name", "")
        enriched.append(item)
    return enriched


from admin import register_admin_routes

register_admin_routes(app, login_required)

# ── Model & MediaPipe ─────────────────────────────────────────────────────────
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU') # Bypass Windows DirectML crash

active_model_type = 'mlp'


try:
    model_cnn = keras.models.load_model(os.path.join(BASE_DIR, "model_cnn.h5"))
    model_mlp = keras.models.load_model(os.path.join(BASE_DIR, "model_mlp.h5"))
    model_hybrid = keras.models.load_model(os.path.join(BASE_DIR, "model_hybrid.h5"))
    classes = np.load(os.path.join(BASE_DIR, "classes.npy"))
    print("[INFO] Loaded CNN, MLP, Hybrid models successfully.")
except Exception as e:
    print(f"[INFO] Error loading CNN/Hybrid models: {e}")
    # Fallback directly to the new MLP model since original model.h5 is deleted
    model_mlp = keras.models.load_model(os.path.join(BASE_DIR, "model_mlp.h5"))
    model_cnn = None
    model_hybrid = None
    classes = np.load(os.path.join(BASE_DIR, "classes.npy"))


# Hand connections for drawing (frozenset of (start, end) tuples)
HAND_CONNECTIONS = HandLandmarksConnections.HAND_CONNECTIONS

# ── App State ─────────────────────────────────────────────────────────────────
state = {
    "current_label":    "",
    "stable_count":     0,
    "last_added_label": "",
    "last_added_t":     0.0,
    "sentence_en":      "",
    "sentence_hi":      "",
    "confidence":       0.0,
    "english_word":     "",
    "hindi_word":       "",
    "emoji":            "",
    "tts_speaking":     False,
    "hand_detected":    False,
    "history":          [],
    # active session
    "active_session_id":  None,
    "active_patient_id":  None,
    "active_user_id":     None,
}


def _reset_session_state():
    state["current_label"]    = ""
    state["stable_count"]     = 0
    state["last_added_label"] = ""
    state["last_added_t"]     = 0.0
    state["sentence_en"]      = ""
    state["sentence_hi"]      = ""
    state["confidence"]       = 0.0
    state["english_word"]     = ""
    state["hindi_word"]       = ""
    state["emoji"]            = ""
    state["hand_detected"]    = False
    state["history"]          = []

STABLE_THRESH  = 5
SPEAK_COOLDOWN = 3.0

en_to_hi = {en: hi for en, hi, _ in HEALTHCARE_SIGNS.values()}

# ── TTS ───────────────────────────────────────────────────────────────────────
_tts_queue   = queue.Queue(maxsize=1)
TTS_AVAILABLE = False


def _play_audio_file(path: str):
    import subprocess, sys
    try:
        if sys.platform.startswith('win'):
            try:
                from playsound import playsound
                playsound(path, block=True)
            except Exception as e:
                print(f"[TTS] Unable to play sound on Windows (playsound missing or error): {e}")
        elif sys.platform == 'darwin':
            subprocess.run(['afplay', path], check=True)
        else:
            for player in ('mpg123', 'mpg321', 'ffplay', 'aplay', 'paplay'):
                try:
                    if player == 'ffplay':
                        subprocess.run(
                            [player, '-nodisp', '-autoexit', '-loglevel', 'quiet', path],
                            check=True, timeout=15)
                    else:
                        subprocess.run([player, '-q', path], check=True, timeout=15)
                    return
                except (FileNotFoundError, subprocess.CalledProcessError):
                    continue
            subprocess.run(['xdg-open', path], check=False)
    except Exception as e:
        print(f"[TTS] Audio playback error: {e}")


def _speak_hindi_gtts(hindi_text: str) -> bool:
    try:
        from gtts import gTTS
        with tempfile.NamedTemporaryFile(suffix='.mp3', delete=False) as f:
            tmp_path = f.name
        gTTS(text=hindi_text, lang='hi', slow=False).save(tmp_path)
        _play_audio_file(tmp_path)
        try: os.unlink(tmp_path)
        except Exception: pass
        return True
    except Exception as e:
        print(f"[TTS] gTTS Hindi failed: {e}")
        return False


def _tts_worker():
    global TTS_AVAILABLE
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)
        voices = engine.getProperty('voices') or []
        english_voice_id = None
        for v in voices:
            vname = (getattr(v, 'name', '') or '').lower()
            vid   = (getattr(v, 'id',   '') or '').lower()
            if ('english' in vname or 'en_' in vid or 'en-' in vid
                    or vid.endswith('en') or 'zira' in vname or 'david' in vname):
                english_voice_id = v.id
                break
        if english_voice_id is None and voices:
            english_voice_id = voices[0].id
        if english_voice_id:
            engine.setProperty('voice', english_voice_id)
        TTS_AVAILABLE = True
    except Exception as e:
        print(f"[TTS] pyttsx3 init failed: {e}")
        engine = None
        TTS_AVAILABLE = True

    try:
        from gtts import gTTS  # noqa
        gtts_ok = True
    except ImportError:
        gtts_ok = False

    while True:
        try:
            en_text, hi_text = _tts_queue.get(timeout=1)
        except queue.Empty:
            continue

        state["tts_speaking"] = True
        try:
            if engine and en_text:
                try:
                    engine.setProperty('rate', 150)
                    engine.say(en_text)
                    engine.runAndWait()
                except Exception as e:
                    print(f"[TTS-EN] error: {e}")

            if not _tts_queue.empty():
                continue

            time.sleep(0.01)

            if hi_text:
                if gtts_ok:
                    success = _speak_hindi_gtts(hi_text)
                    if not success and engine:
                        try:
                            engine.say(hi_text)
                            engine.runAndWait()
                        except Exception:
                            pass
                elif engine:
                    try:
                        engine.say(hi_text)
                        engine.runAndWait()
                    except Exception as e:
                        print(f"[TTS-HI] fallback error: {e}")
        finally:
            state["tts_speaking"] = False


threading.Thread(target=_tts_worker, daemon=True).start()


def speak_bilingual(en_text: str, hi_text: str):
    try:
        _tts_queue.get_nowait()
    except queue.Empty:
        pass
    try:
        _tts_queue.put_nowait((en_text, hi_text))
    except queue.Full:
        pass


# ── Landmark Helpers ──────────────────────────────────────────────────────────
def calc_landmark_list(image, landmarks):
    """landmarks is a list of NormalizedLandmark objects (Tasks API)."""
    h, w = image.shape[:2]
    return [
        [min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)]
        for lm in landmarks
    ]

def pre_process_landmark(landmark_list):
    temp = copy.deepcopy(landmark_list)
    bx, by = temp[0]
    for i in range(len(temp)):
        temp[i][0] -= bx
        temp[i][1] -= by
    flat    = list(itertools.chain.from_iterable(temp))
    max_val = max(map(abs, flat)) or 1
    return [v / max_val for v in flat]


# ── Sentence Builder ──────────────────────────────────────────────────────────
def build_sentence(english_word: str, hindi_word: str):
    mapping = {
        "Emergency":  ("This is an emergency. Please help me.",  "यह आपातकाल है। कृपया मेरी मदद करें।"),
        "Help":       ("Please help me.",                         "कृपया मेरी मदद करें।"),
        "Pain":       ("I have pain.",                            f"मुझे {hindi_word} है।"),
        "Fever":      ("I have fever.",                           f"मुझे {hindi_word} है।"),
        "Headache":   ("I have headache.",                        f"मुझे {hindi_word} है।"),
        "Dizziness":  ("I feel dizzy.",                           f"मुझे {hindi_word} है।"),
        "Water":      ("I want water.",                           f"मुझे {hindi_word} चाहिए।"),
        "Food":       ("I want food.",                            f"मुझे {hindi_word} चाहिए।"),
        "Medicine":   ("I want medicine.",                        f"मुझे {hindi_word} चाहिए।"),
        "Doctor":     ("I need a doctor.",                        "मुझे डॉक्टर चाहिए।"),
        "Bathroom":   ("I need to use the bathroom.",             "मुझे शौचालय जाना है।"),
        "Family":     ("Please call my family.",                  "कृपया मेरे परिवार को बुलाइए।"),
        "Stop/Wait":  ("Please wait.",                            "कृपया रुकिए।"),
        "Yes":        ("Yes.",                                    "हाँ।"),
        "No":         ("No.",                                     "नहीं।"),
    }
    if english_word in mapping:
        return mapping[english_word]
    return english_word, (hindi_word or english_word)


# ── Video Stream ──────────────────────────────────────────────────────────────
def _draw_hand_landmarks_on_image(frame, hand_landmarks_list):
    """Draw hand landmarks & connections on a BGR frame using the Tasks API."""
    landmark_style = mp_drawing_styles.get_default_hand_landmarks_style()
    connection_style = mp_drawing_styles.get_default_hand_connections_style()
    for hand_landmarks in hand_landmarks_list:
        mp_drawing.draw_landmarks(
            frame, hand_landmarks, HAND_CONNECTIONS,
            landmark_style, connection_style,
        )


def generate_frames():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    # Create HandLandmarker with the Tasks API
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    landmarker = HandLandmarker.create_from_options(options)

    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break

            image = cv2.flip(image, 1)
            frame = copy.deepcopy(image)

            # Convert BGR → RGB and wrap in a MediaPipe Image
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = landmarker.detect(mp_image)

            detected_label = None
            confidence_val = 0.0

            if results.hand_landmarks:
                state["hand_detected"] = True

                # Draw landmarks on frame
                _draw_hand_landmarks_on_image(frame, results.hand_landmarks)

                for hand_lm in results.hand_landmarks:
                    lm_list   = calc_landmark_list(frame, hand_lm)
                    
                    x_coords = [p[0] for p in lm_list]
                    y_coords = [p[1] for p in lm_list]
                    h, w = frame.shape[:2]
                    padding = 20
                    x_min = max(0, min(x_coords) - padding)
                    y_min = max(0, min(y_coords) - padding)
                    x_max = min(w, max(x_coords) + padding)
                    y_max = min(h, max(y_coords) + padding)
                    
                    hand_crop = frame[y_min:y_max, x_min:x_max]
                    
                    # Ensure crop is valid
                    if hand_crop.shape[0] > 0 and hand_crop.shape[1] > 0:
                        hand_img_resized = cv2.resize(cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB), (128, 128))
                        hand_img_normalized = np.expand_dims(hand_img_resized / 255.0, axis=0)
                    else:
                        hand_img_normalized = np.zeros((1, 128, 128, 3))
                        
                    processed = pre_process_landmark(lm_list)
                    lm_input  = np.expand_dims(np.array(processed), axis=0)
                    
                    if active_model_type == 'cnn' and model_cnn is not None:
                        preds = model_cnn.predict(hand_img_normalized, verbose=0)
                    elif active_model_type == 'hybrid' and model_hybrid is not None:
                        preds = model_hybrid.predict({'image_input': hand_img_normalized, 'landmark_input': lm_input}, verbose=0)

                    else: # 'mlp' or fallback
                        preds = model_mlp.predict(lm_input, verbose=0)
                        
                    idx = int(np.argmax(preds, axis=1)[0])
                    confidence_val = float(preds[0][idx])
                    detected_label = classes[idx]

                if detected_label == state["current_label"]:
                    state["stable_count"] += 1
                else:
                    state["current_label"] = detected_label
                    state["stable_count"]  = 0

                if state["stable_count"] == STABLE_THRESH and confidence_val > 0.75:
                    label = state["current_label"]
                    sign  = HEALTHCARE_SIGNS.get(label)

                    if sign:
                        english, hindi, emoji = sign
                    else:
                        english, hindi, emoji = label, label, "🤟"

                    now = time.time()
                    is_new    = (label != state["last_added_label"])
                    is_repeat = (label == state["last_added_label"]
                                 and (now - state["last_added_t"]) > SPEAK_COOLDOWN)

                    if is_new or is_repeat:
                        state["last_added_label"] = label
                        state["last_added_t"]     = now
                        state["confidence"]       = confidence_val
                        state["english_word"]     = english
                        state["hindi_word"]       = hindi
                        state["emoji"]            = emoji

                        sen_en, sen_hi = build_sentence(english, hindi)
                        state["sentence_en"] = sen_en
                        state["sentence_hi"] = sen_hi

                        speak_bilingual(sen_en, sen_hi)

                        ts = datetime.now().strftime("%H:%M:%S")
                        history_entry = {
                            "en":        sen_en,
                            "hi":        sen_hi,
                            "emoji":     emoji,
                            "time":      ts,
                            "label":     label,
                            "confidence": round(confidence_val * 100, 1),
                        }

                        recent = [h["en"] for h in state["history"][:3]]
                        if sen_en not in recent:
                            state["history"].insert(0, history_entry)
                            state["history"] = state["history"][:50]

                            # Persist to CSV if a session is active
                            if state["active_session_id"]:
                                _append_csv(SESSIONS_CSV, SESSIONS_FIELDS, {
                                    "session_id":   state["active_session_id"],
                                    "patient_id":   state["active_patient_id"] or "",
                                    "user_id":      state["active_user_id"] or "",
                                    "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "gesture_label":label,
                                    "english_word": english,
                                    "hindi_word":   hindi,
                                    "sentence_en":  sen_en,
                                    "sentence_hi":  sen_hi,
                                    "confidence":   round(confidence_val * 100, 1),
                                })

                elif state["stable_count"] > STABLE_THRESH:
                    state["confidence"] = confidence_val

            else:
                state["hand_detected"]   = False
                state["current_label"]   = ""
                state["stable_count"]    = 0
                state["confidence"]      = 0.0
                state["english_word"]    = ""
                state["hindi_word"]      = ""
                state["emoji"]           = ""

            _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n'
    finally:
        landmarker.close()
        cap.release()


# Model Selection route removed per user request

# ══════════════════════════════════════════════════════════════════════════════
# AUTH ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        data = request.form
        username  = data.get("username", "").strip()
        email     = data.get("email", "").strip().lower()
        password  = data.get("password", "")
        confirm   = data.get("confirm_password", "")
        full_name = data.get("full_name", "").strip()
        hospital  = data.get("hospital", "").strip()
        department= data.get("department", "").strip()
        role      = data.get("role", "staff")

        # Validations
        if not all([username, email, password, full_name, hospital]):
            flash("All required fields must be filled.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)
        if password != confirm:
            flash("Passwords do not match.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)
        if len(password) < 6:
            flash("Password must be at least 6 characters.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)
        if _find_user(username=username):
            flash("Username already taken.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)
        if _find_user(email=email):
            flash("Email already registered.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)
        if not _is_allowed_hospital(hospital):
            flash("Please select a valid Pune hospital from the list.", "error")
            return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)

        user_id = f"USR{int(time.time()*1000)}"
        _append_csv(USERS_CSV, USERS_FIELDS, {
            "user_id":      user_id,
            "username":     username,
            "email":        email,
            "password_hash":_hash_pw(password),
            "role":         role,
            "full_name":    full_name,
            "hospital":     _canonical_hospital_name(hospital),
            "department":   department,
            "created_at":   datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        flash("Account created successfully! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("signup.html", pune_hospitals=PUNE_HOSPITALS)


@app.route('/login', methods=['GET', 'POST'])
def login():
    if "user_id" in session:
        return redirect(url_for("dashboard"))

    if request.method == 'POST':
        auth_mode = request.form.get("auth_mode", "user").strip().lower()
        login_value = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        hospital = request.form.get("hospital", "").strip()

        if auth_mode == "admin":
            if not _is_allowed_hospital(hospital):
                flash("Please select a valid hospital for admin login.", "error")
                return render_template("login.html", pune_hospitals=PUNE_HOSPITALS, active_auth_mode="admin")
            if login_value == ADMIN_USERNAME and password == ADMIN_PASSWORD:
                session["user_id"]   = ADMIN_USER_ID
                session["username"]  = ADMIN_USERNAME
                session["full_name"] = "Hospital Admin"
                session["role"]      = "admin"
                session["hospital"]  = _canonical_hospital_name(hospital)
                return redirect(url_for("admin_panel"))
            flash("Invalid admin credentials.", "error")
            return render_template("login.html", pune_hospitals=PUNE_HOSPITALS, active_auth_mode="admin")

        if login_value == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            session["user_id"]   = ADMIN_USER_ID
            session["username"]  = ADMIN_USERNAME
            session["full_name"] = "Hospital Admin"
            session["role"]      = "admin"
            session["hospital"]  = _canonical_hospital_name(hospital) if _is_allowed_hospital(hospital) else ""
            return redirect(url_for("admin_panel"))

        user = _find_user(username=login_value) or _find_user(email=login_value.lower())
        if not user or user["password_hash"] != _hash_pw(password):
            flash("Invalid username/email or password.", "error")
            return render_template("login.html", pune_hospitals=PUNE_HOSPITALS, active_auth_mode="user")
        if not _is_allowed_hospital(hospital):
            flash("Login is allowed only from a listed Pune hospital.", "error")
            return render_template("login.html", pune_hospitals=PUNE_HOSPITALS, active_auth_mode="user")

        session["user_id"]   = user["user_id"]
        session["username"]  = user["username"]
        session["full_name"] = user["full_name"]
        session["role"]      = user["role"]
        session["hospital"]  = _canonical_hospital_name(hospital)
        return redirect(url_for("dashboard"))

    return render_template("login.html", pune_hospitals=PUNE_HOSPITALS, active_auth_mode="user")


@app.route('/logout')
def logout():
    # End any active session
    state["active_session_id"] = None
    state["active_patient_id"] = None
    state["active_user_id"]    = None
    state["history"]           = []
    session.clear()
    return redirect(url_for("login"))


# ══════════════════════════════════════════════════════════════════════════════
# DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/dashboard')
@login_required
def dashboard():
    patients = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
    # Only show patients registered by this user (or all if admin)
    if session.get("role") != "admin":
        patients = [p for p in patients if p["registered_by"] == session["user_id"]]
    patients = _enrich_patients_with_hospital(patients)
    return render_template("dashboard.html",
                           patients=patients,
                           user=session)


# ══════════════════════════════════════════════════════════════════════════════
# PATIENT ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/patient/register', methods=['GET', 'POST'])
@login_required
def patient_register():
    if session.get("role") == "patient":
        flash("Patient accounts cannot register new patients.", "error")
        return redirect(url_for("dashboard"))

    if request.method == 'POST':
        data = request.form
        required = ["full_name", "age", "gender"]
        if not all(data.get(f, "").strip() for f in required):
            flash("Name, age and gender are required.", "error")
            return render_template("patient_register.html")

        patient_id = f"PAT{int(time.time()*1000)}"
        _append_csv(PATIENTS_CSV, PATIENTS_FIELDS, {
            "patient_id":       patient_id,
            "full_name":        data.get("full_name", "").strip(),
            "age":              data.get("age", "").strip(),
            "gender":           data.get("gender", "").strip(),
            "blood_group":      data.get("blood_group", "").strip(),
            "contact":          data.get("contact", "").strip(),
            "address":          data.get("address", "").strip(),
            "diagnosis":        data.get("diagnosis", "").strip(),
            "attending_doctor": data.get("attending_doctor", "").strip(),
            "registered_by":    session["user_id"],
            "registered_at":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        flash(f"Patient registered successfully! ID: {patient_id}", "success")
        return redirect(url_for("dashboard"))

    return render_template("patient_register.html")


@app.route('/patient/<patient_id>')
@login_required
def patient_detail(patient_id):
    patients = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
    patient  = next((p for p in patients if p["patient_id"] == patient_id), None)
    if not patient:
        flash("Patient not found.", "error")
        return redirect(url_for("dashboard"))

    patient = _enrich_patients_with_hospital([patient])[0]

    # Get all sessions for this patient
    sessions_data = _read_csv(SESSIONS_CSV, SESSIONS_FIELDS)
    pat_sessions  = [s for s in sessions_data if s["patient_id"] == patient_id]

    return render_template("patient_detail.html",
                           patient=patient,
                           sessions=pat_sessions)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN DETECTION VIEW
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/')
@login_required
def index():
    patients = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
    if session.get("role") != "admin":
        patients = [p for p in patients if p["registered_by"] == session["user_id"]]
    patients = _enrich_patients_with_hospital(patients)
    return render_template("index.html",
                           healthcare_signs=HEALTHCARE_SIGNS,
                           patients=patients,
                           user=session,
                           active_patient_id=state["active_patient_id"])


# ══════════════════════════════════════════════════════════════════════════════
# SESSION MANAGEMENT API
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/session/start', methods=['POST'])
@login_required
def start_session():
    data       = request.get_json() or {}
    patient_id = data.get("patient_id", "")
    session_id = f"SES{int(time.time()*1000)}"

    _reset_session_state()
    state["active_session_id"] = session_id
    state["active_patient_id"] = patient_id
    state["active_user_id"]    = session["user_id"]

    return jsonify({"status": "started", "session_id": session_id})


@app.route('/session/end', methods=['POST'])
@login_required
def end_session():
    state["active_session_id"] = None
    state["active_patient_id"] = None
    state["active_user_id"]    = None
    _reset_session_state()
    flash("Session ended and saved successfully.", "success")
    return redirect(url_for("dashboard"))


@app.route('/sound/hospital_beeps.mp3')
def sound_beep():
    # Serve the local beep file placed next to app.py
    path = os.path.join(BASE_DIR, 'hospital_beeps.mp3')
    if os.path.exists(path):
        return send_file(path, mimetype='audio/mpeg')
    return ('', 404)


@app.route('/alert/emergency', methods=['POST'])
@login_required
def alert_emergency():
    """Manual emergency alert triggered from client.

    Records a session row (so it appears in exports) and returns JSON.
    The client is responsible for playing/stopping the beep loop.
    """
    data = request.get_json() or {}
    action = data.get('action', 'start')

    session_id = state.get('active_session_id') or f"SES{int(time.time()*1000)}"
    patient_id = state.get('active_patient_id') or ''
    user_id = state.get('active_user_id') or session.get('user_id', '')

    now_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if action == 'start':
        english = 'Emergency (Manual)'
        hindi = 'आपातकाल (मैन्युअल)'
        label = 'E'
    else:
        english = 'Emergency Stopped (Manual)'
        hindi = 'आपातकाल रुका (मैन्युअल)'
        label = 'E_STOP'

    _append_csv(SESSIONS_CSV, SESSIONS_FIELDS, {
        'session_id': session_id,
        'patient_id': patient_id,
        'user_id': user_id,
        'timestamp': now_ts,
        'gesture_label': label,
        'english_word': english,
        'hindi_word': hindi,
        'sentence_en': english,
        'sentence_hi': hindi,
        'confidence': ''
    })

    return jsonify({'status': 'ok', 'action': action, 'session_id': session_id})


# ══════════════════════════════════════════════════════════════════════════════
# PDF EXPORT
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/export/pdf/<session_id>')
@login_required
def export_pdf(session_id):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable)
    from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
    from xml.sax.saxutils import escape

    # Load data
    sessions_data = _read_csv(SESSIONS_CSV, SESSIONS_FIELDS)
    gestures      = [s for s in sessions_data if s["session_id"] == session_id]

    if not gestures:
        flash("No gesture data found for this session.", "error")
        return redirect(url_for("dashboard"))

    patient_id = gestures[0]["patient_id"]
    user_id    = gestures[0]["user_id"]

    patients   = _read_csv(PATIENTS_CSV, PATIENTS_FIELDS)
    users      = _read_csv(USERS_CSV, USERS_FIELDS)
    patient    = next((p for p in patients if p["patient_id"] == patient_id), {})
    staff      = next((u for u in users if u["user_id"] == user_id), {})
    patient_hospital = staff.get("hospital") or patient.get("hospital") or "N/A"
    staff_name = staff.get("full_name", "N/A")
    staff_role = staff.get("role", "N/A")
    patient_name = patient.get("full_name", "patient")

    # Build PDF in temp file
    tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
    tmp.close()

    doc = SimpleDocTemplate(
        tmp.name, pagesize=A4,
        rightMargin=2*cm, leftMargin=2*cm,
        topMargin=2.5*cm, bottomMargin=2*cm
    )

    styles = getSampleStyleSheet()
    BLUE   = colors.HexColor("#1a56db")
    TEAL   = colors.HexColor("#0f766e")
    NAVY   = colors.HexColor("#0f172a")
    GOLD   = colors.HexColor("#c18f2c")
    LGRAY  = colors.HexColor("#f3f4f6")
    LBLUE  = colors.HexColor("#eff6ff")
    LGREEN = colors.HexColor("#ecfdf5")
    DGRAY  = colors.HexColor("#374151")
    MID    = colors.HexColor("#6b7280")
    BORDER = colors.HexColor("#dbe3ef")

    title_style = ParagraphStyle("title", parent=styles["Title"],
                                 fontSize=22, textColor=NAVY,
                                 spaceAfter=2, alignment=TA_CENTER)
    sub_style   = ParagraphStyle("sub", parent=styles["Normal"],
                                 fontSize=10, textColor=TEAL,
                                 spaceAfter=2, alignment=TA_CENTER)
    badge_style = ParagraphStyle("badge", parent=styles["Normal"],
                                 fontSize=8.5, textColor=colors.white,
                                 alignment=TA_CENTER, leading=10)
    h2_style    = ParagraphStyle("h2", parent=styles["Heading2"],
                                 fontSize=13, textColor=NAVY,
                                 spaceBefore=14, spaceAfter=6)
    label_style = ParagraphStyle("label", parent=styles["Normal"],
                                 fontSize=8.5, textColor=MID)
    value_style = ParagraphStyle("value", parent=styles["Normal"],
                                 fontSize=11, textColor=DGRAY)
    note_style  = ParagraphStyle("note", parent=styles["Normal"],
                                 fontSize=8, textColor=colors.grey,
                                 alignment=TA_CENTER, spaceBefore=6)
    small_center = ParagraphStyle("small_center", parent=styles["Normal"],
                                  fontSize=8.5, textColor=MID,
                                  alignment=TA_CENTER)

    def pcell(text, style=value_style):
        return Paragraph(escape(str(text or "")), style)

    table_width = doc.width - 0.15 * cm

    story = []

    # ── Header ──
    header_table = Table([
        [Paragraph("ISL Healthcare Assistant", title_style)],
        [Paragraph("Indian Sign Language Session Report", sub_style)],
        [Paragraph(f"Hospital: <b>{patient_hospital}</b>", badge_style)],
    ], colWidths=[16*cm])
    header_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 2), NAVY),
        ("TEXTCOLOR", (0, 0), (0, 2), colors.white),
        ("ALIGN", (0, 0), (0, 2), "CENTER"),
        ("TOPPADDING", (0, 0), (0, 0), 14),
        ("BOTTOMPADDING", (0, 2), (0, 2), 14),
        ("LEFTPADDING", (0, 0), (0, 2), 12),
        ("RIGHTPADDING", (0, 0), (0, 2), 12),
        ("LINEBELOW", (0, 2), (0, 2), 1.2, GOLD),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=1.1, color=BLUE))
    story.append(Spacer(1, 8))

    # Report meta
    generated_at = datetime.now().strftime("%d %B %Y, %I:%M %p")
    meta_data = [
        [pcell("REPORT GENERATED", label_style), pcell(generated_at),
         pcell("SESSION ID", label_style), pcell(session_id)],
        [pcell("HOSPITAL", label_style), pcell(patient_hospital),
         pcell("PATIENT", label_style), pcell(patient_name)],
    ]
    meta_table = Table(meta_data, colWidths=[2.9*cm, 5.0*cm, 2.9*cm, table_width - (2.9*cm + 5.0*cm + 2.9*cm)])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.white),
        ("BOX", (0, 0), (-1, -1), 0.8, BORDER),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER),
        ("BACKGROUND", (0, 0), (0, -1), LBLUE),
        ("BACKGROUND", (2, 0), (2, -1), LGREEN),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (1, 0), (1, -1), 9),
        ("LEFTPADDING", (3, 0), (3, -1), 9),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 14))

    # ── Patient Info ──
    story.append(Paragraph("Patient Information", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=TEAL))
    story.append(Spacer(1, 6))

    p_data = [
           [pcell("Full Name", label_style),       pcell(patient.get("full_name", "N/A")),
            pcell("Patient ID", label_style),      pcell(patient.get("patient_id", "N/A"))],
           [pcell("Age", label_style),             pcell(patient.get("age", "N/A")),
            pcell("Gender", label_style),          pcell(patient.get("gender", "N/A"))],
           [pcell("Hospital", label_style),        pcell(patient_hospital),
            pcell("Registered By", label_style),   pcell(staff_name)],
           [pcell("Blood Group", label_style),     pcell(patient.get("blood_group", "N/A")),
            pcell("Contact", label_style),         pcell(patient.get("contact", "N/A"))],
           [pcell("Diagnosis", label_style),       pcell(patient.get("diagnosis", "N/A")),
            pcell("Attending Doctor", label_style),pcell(patient.get("attending_doctor", "N/A"))],
           [pcell("Address", label_style),         pcell(patient.get("address", "N/A")),
            pcell("Registered At", label_style),   pcell(patient.get("registered_at", "N/A"))],
    ]

    pt = Table(p_data, colWidths=[2.7*cm, 5.6*cm, 3.0*cm, table_width - (2.7*cm + 5.6*cm + 3.0*cm)])
    pt.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), LBLUE),
        ("BACKGROUND",  (2,0), (2,-1), LGREEN),
        ("TEXTCOLOR",   (0,0), (0,-1), NAVY),
        ("TEXTCOLOR",   (2,0), (2,-1), NAVY),
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",    (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("PADDING",     (0,0), (-1,-1), 7),
        ("GRID",        (0,0), (-1,-1), 0.5, BORDER),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(pt)
    story.append(Spacer(1, 14))

    # ── Staff Info ──
    story.append(Paragraph("Attending Staff", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=TEAL))
    story.append(Spacer(1, 6))

    s_data = [
        [pcell("Staff Name", label_style),  pcell(staff.get("full_name", "N/A")),
         pcell("Username", label_style),    pcell(staff.get("username", "N/A"))],
        [pcell("Hospital", label_style),    pcell(staff.get("hospital", "N/A")),
         pcell("Department", label_style),  pcell(staff.get("department", "N/A"))],
        [pcell("Role", label_style),        pcell(staff_role),
         pcell("Email", label_style),       pcell(staff.get("email", "N/A"))],
    ]
    st = Table(s_data, colWidths=[2.7*cm, 5.6*cm, 3.0*cm, table_width - (2.7*cm + 5.6*cm + 3.0*cm)])
    st.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,-1), LGREEN),
        ("BACKGROUND",  (2,0), (2,-1), LBLUE),
        ("TEXTCOLOR",   (0,0), (0,-1), NAVY),
        ("TEXTCOLOR",   (2,0), (2,-1), NAVY),
        ("FONTNAME",    (0,0), (0,-1), "Helvetica-Bold"),
        ("FONTNAME",    (2,0), (2,-1), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("PADDING",     (0,0), (-1,-1), 7),
        ("GRID",        (0,0), (-1,-1), 0.5, BORDER),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(st)
    story.append(Spacer(1, 14))

    # ── Gesture Log ──
    story.append(Paragraph("Gesture Detection Log", h2_style))
    story.append(HRFlowable(width="100%", thickness=0.5, color=TEAL))
    story.append(Spacer(1, 6))

    # Summary counts
    total_gestures = len(gestures)
    unique_signs   = len(set(g["gesture_label"] for g in gestures))
    avg_conf       = (sum(float(g.get("confidence", 0)) for g in gestures) / total_gestures
                      if total_gestures else 0)

    summary_data = [
        [pcell("Total Gestures", label_style), pcell(total_gestures),
         pcell("Unique Signs", label_style), pcell(unique_signs),
         pcell("Avg Confidence", label_style), pcell(f"{avg_conf:.1f}%")],
    ]
    sum_t = Table(summary_data, colWidths=[3.0*cm, 2.0*cm, 2.7*cm, 2.0*cm, 3.0*cm, table_width - (3.0*cm + 2.0*cm + 2.7*cm + 2.0*cm + 3.0*cm)])
    sum_t.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (0,0), TEAL),
        ("BACKGROUND",  (2,0), (2,0), BLUE),
        ("BACKGROUND",  (4,0), (4,0), GOLD),
        ("TEXTCOLOR",   (0,0), (0,0), colors.white),
        ("TEXTCOLOR",   (2,0), (2,0), colors.white),
        ("TEXTCOLOR",   (4,0), (4,0), colors.white),
        ("FONTNAME",    (0,0), (0,0), "Helvetica-Bold"),
        ("FONTNAME",    (2,0), (2,0), "Helvetica-Bold"),
        ("FONTNAME",    (4,0), (4,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 9),
        ("ALIGN",       (0,0), (-1,-1), "CENTER"),
        ("PADDING",     (0,0), (-1,-1), 8),
        ("GRID",        (0,0), (-1,-1), 0.5, BORDER),
    ]))
    story.append(sum_t)
    story.append(Spacer(1, 10))

    # Gesture table
    g_header = ["#", "Timestamp", "Sign", "English", "Sentence", "Confidence"]
    g_rows   = [g_header]
    for i, g in enumerate(gestures, 1):
        g_rows.append([
            pcell(i),
            pcell(g.get("timestamp", "")[-8:]),       # show HH:MM:SS only
            pcell(g.get("gesture_label", "")),
            pcell(g.get("english_word", "")),
            pcell(g.get("sentence_en", "")[:70] + ("..." if len(g.get("sentence_en", "")) > 70 else "")),
            pcell(f"{g.get('confidence', '')}%"),
        ])

    gt = Table(g_rows, colWidths=[0.9*cm, 2.2*cm, 1.4*cm, 2.7*cm, 7.0*cm, table_width - (0.9*cm + 2.2*cm + 1.4*cm + 2.7*cm + 7.0*cm)])
    gt.setStyle(TableStyle([
        ("BACKGROUND",  (0,0), (-1,0), NAVY),
        ("TEXTCOLOR",   (0,0), (-1,0), colors.white),
        ("FONTNAME",    (0,0), (-1,0), "Helvetica-Bold"),
        ("FONTSIZE",    (0,0), (-1,-1), 8),
        ("ALIGN",       (0,0), (0,-1), "CENTER"),
        ("ALIGN",       (5,0), (5,-1), "CENTER"),
        ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, LGRAY]),
        ("GRID",        (0,0), (-1,-1), 0.4, BORDER),
        ("PADDING",     (0,0), (-1,-1), 5),
        ("VALIGN",      (0,0), (-1,-1), "MIDDLE"),
    ]))
    story.append(gt)
    story.append(Spacer(1, 16))

    # ── Footer note ──
    story.append(HRFlowable(width="100%", thickness=1, color=LGRAY))
    story.append(Paragraph(
        "This report was automatically generated by ISL Healthcare Assistant. "
        "It is intended to supplement — not replace — clinical documentation. "
        f"Please attach to the patient's medical record as appropriate. Hospital: {patient_hospital}.",
        note_style
    ))

    doc.build(story)

    safe_patient_name = patient_name.replace(" ", "_")
    safe_hospital = patient_hospital.replace(" ", "_").replace("&", "and")
    filename = f"ISL_Report_{safe_hospital}_{safe_patient_name}_{session_id[:8]}.pdf"
    return send_file(tmp.name, as_attachment=True,
                     download_name=filename,
                     mimetype="application/pdf")


# ══════════════════════════════════════════════════════════════════════════════
# EXISTING API ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
@login_required
def status():
    return jsonify({
        "label":            state["current_label"],
        "english":          state["english_word"],
        "hindi":            state["hindi_word"],
        "emoji":            state["emoji"],
        "confidence":       round(state["confidence"] * 100, 1),
        "sentence_en":      state["sentence_en"],
        "sentence_hi":      state["sentence_hi"],
        "tts_speaking":     state["tts_speaking"],
        "hand_detected":    state["hand_detected"],
        "history":          state["history"][:10],
        "active_session":   state["active_session_id"],
        "active_patient":   state["active_patient_id"],
    })

@app.route('/clear', methods=['POST'])
@login_required
def clear():
    state["sentence_en"]      = ""
    state["sentence_hi"]      = ""
    state["last_added_label"] = ""
    state["last_added_t"]     = 0.0
    state["english_word"]     = ""
    state["hindi_word"]       = ""
    state["emoji"]            = ""
    return jsonify({"status": "cleared"})

@app.route('/speak', methods=['POST'])
@login_required
def speak_route():
    data = request.get_json() or {}
    en   = data.get("en", "")
    hi   = data.get("hi", "")
    if en:
        speak_bilingual(en, hi)
    return jsonify({"status": "queued"})

@app.route('/history/export/csv')
@login_required
def export_history_csv():
    """Export all gesture sessions as a CSV download."""
    sessions_data = _read_csv(SESSIONS_CSV, SESSIONS_FIELDS)
    if not sessions_data:
        flash("No session data to export.", "error")
        return redirect(url_for("dashboard"))

    users_by_id = {u["user_id"]: u for u in _read_csv(USERS_CSV, USERS_FIELDS)}
    augmented_rows = []
    for row in sessions_data:
        staff = users_by_id.get(row.get("user_id"), {})
        item = dict(row)
        item["hospital"] = staff.get("hospital", "")
        item["staff_name"] = staff.get("full_name", "")
        augmented_rows.append(item)

    fieldnames = SESSIONS_FIELDS + ["hospital", "staff_name"]

    tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w",
                                      encoding="utf-8", newline="")
    writer = csv.DictWriter(tmp, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(augmented_rows)
    tmp.close()
    return send_file(tmp.name, as_attachment=True,
                     download_name="isl_sessions_with_hospital.csv",
                     mimetype="text/csv")


if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)
