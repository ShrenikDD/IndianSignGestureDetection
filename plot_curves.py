import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
import time

# --- Setup and Configuration ---
# Setting visible devices to empty to bypass GPU issues on Windows if necessary
tf.config.set_visible_devices([], 'GPU')

DATASET_PATH = 'Indian' 
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20

# --- MediaPipe Initialization ---
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = HandLandmarker.create_from_options(options)

# --- Helper Function: Process Landmarks (Exact same as train_models.py) ---
def process_landmarks(image_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = landmarker.detect(mp_image)
    if not results.hand_landmarks:
        return np.zeros(42) 
    
    landmark_list = []
    h, w, c = image_rgb.shape
    for lm in results.hand_landmarks[0]:
        landmark_list.append([min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)])
        
    base_x, base_y = landmark_list[0]
    temp_landmark_list = []
    for point in landmark_list:
        temp_landmark_list.append([point[0] - base_x, point[1] - base_y])
        
    flat_list = [item for sublist in temp_landmark_list for item in sublist]
    max_value = max(list(map(abs, flat_list))) if max(list(map(abs, flat_list))) != 0 else 1.0
    normalized_list = [n / max_value for n in flat_list]
    return np.array(normalized_list)

# --- Data Loading and Preprocessing ---
if os.path.exists('images.npy') and os.path.exists('landmarks.npy') and os.path.exists('labels.npy'):
    print("Loading cached dataset arrays...")
    images = np.load('images.npy')
    landmarks = np.load('landmarks.npy')
    labels = np.load('labels.npy')
    classes = sorted(os.listdir(DATASET_PATH))
else:
    # If cache not found, use original loading logic
    images = []
    landmarks = []
    labels = []
    classes = sorted(os.listdir(DATASET_PATH))
    print(f"Found {len(classes)} classes. Processing...")
    
    for i, class_name in enumerate(classes):
        class_dir = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_dir): continue
        img_files = os.listdir(class_dir)
        for img_name in img_files:
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
            img = cv2.flip(img, 1) 
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            lm_features = process_landmarks(img_rgb)
            img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            images.append(img_resized)
            landmarks.append(lm_features)
            labels.append(class_name)
    
    images = np.array(images) / 255.0
    landmarks = np.array(landmarks)
    labels = np.array(labels)

le = LabelEncoder()
y = le.fit_transform(labels)
num_classes = len(classes)

X_img_train, X_img_test, X_lm_train, X_lm_test, y_train, y_test = train_test_split(
    images, landmarks, y, test_size=0.2, random_state=42
)

# --- Model Architectures ---
def build_cnn():
    model = models.Sequential([
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def build_mlp():
    model = models.Sequential([
        layers.Input(shape=(42,)),
        layers.Dense(1024, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(632, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(328, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(152, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

# --- Training and Capturing History ---
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("\n--- Training CNN ---")
cnn_model = build_cnn()
cnn_history = cnn_model.fit(
    X_img_train, y_train, 
    validation_data=(X_img_test, y_test), 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE, 
    callbacks=[early_stop]
)

print("\n--- Training MLP (Landmarks) ---")
mlp_model = build_mlp()
mlp_history = mlp_model.fit(
    X_lm_train, y_train, 
    validation_data=(X_lm_test, y_test), 
    epochs=EPOCHS, 
    batch_size=BATCH_SIZE, 
    callbacks=[early_stop]
)

# --- Plotting Functions ---
def save_plot(history, metric, title, filename, ylabel):
    plt.figure(figsize=(10, 6))
    plt.plot(history.history[metric], label='Train ' + metric.capitalize())
    plt.plot(history.history['val_' + metric], label='Validation ' + metric.capitalize())
    plt.title(title)
    plt.xlabel('Epochs')
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()

# --- Generating and Saving Curves ---

# 1. MLP Loss Curve
save_plot(mlp_history, 'loss', 'MLP Training Loss vs Validation Loss', 'mlp_loss_curve.png', 'Loss')

# 2. MLP Accuracy Curve
save_plot(mlp_history, 'accuracy', 'MLP Training Accuracy vs Validation Accuracy', 'mlp_accuracy_curve.png', 'Accuracy')

# 3. CNN Loss Curve
save_plot(cnn_history, 'loss', 'CNN Training Loss vs Validation Loss', 'cnn_loss_curve.png', 'Loss')

# 4. CNN Accuracy Curve
save_plot(cnn_history, 'accuracy', 'CNN Training Accuracy vs Validation Accuracy', 'cnn_accuracy_curve.png', 'Accuracy')

print("\nPlots generated and saved successfully:")
print("- mlp_loss_curve.png")
print("- mlp_accuracy_curve.png")
print("- cnn_loss_curve.png")
print("- cnn_accuracy_curve.png")
