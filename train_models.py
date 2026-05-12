import os
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import HandLandmarker, HandLandmarkerOptions
import time

# Configuration
DATASET_PATH = 'Indian' # Path to your image dataset
IMG_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20

# MediaPipe Initialization
options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='hand_landmarker.task'),
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)
landmarker = HandLandmarker.create_from_options(options)

# Helper Function: Extract and Normalize Landmarks
def process_landmarks(image_rgb):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    results = landmarker.detect(mp_image)
    if not results.hand_landmarks:
        return np.zeros(42) # Return zeros if no hand detected
    
    landmark_list = []
    h, w, c = image_rgb.shape
    for lm in results.hand_landmarks[0]:
        landmark_list.append([min(int(lm.x * w), w - 1), min(int(lm.y * h), h - 1)])
        
    # Pre-process: Translation and Scale Invariance (same as your original logic)
    base_x, base_y = landmark_list[0]
    temp_landmark_list = []
    for point in landmark_list:
        temp_landmark_list.append([point[0] - base_x, point[1] - base_y])
        
    flat_list = [item for sublist in temp_landmark_list for item in sublist]
    max_value = max(list(map(abs, flat_list))) if max(list(map(abs, flat_list))) != 0 else 1.0
    normalized_list = [n / max_value for n in flat_list]
    return np.array(normalized_list)

# 1. Data Loading
if os.path.exists('images.npy') and os.path.exists('landmarks.npy') and os.path.exists('labels.npy'):
    print("Loading cached dataset arrays...")
    images = np.load('images.npy')
    landmarks = np.load('landmarks.npy')
    labels = np.load('labels.npy')
    classes = sorted(os.listdir(DATASET_PATH))
else:
    images = []
    landmarks = []
    labels = []

    classes = sorted(os.listdir(DATASET_PATH))
    print(f"Found {len(classes)} classes: {classes}")

    total_classes = len(classes)
    for i, class_name in enumerate(classes):
        class_dir = os.path.join(DATASET_PATH, class_name)
        if not os.path.isdir(class_dir): continue
            
        print(f"[{i+1}/{total_classes}] Processing class: {class_name}")
        start_time = time.time()
        
        img_files = os.listdir(class_dir)
        for j, img_name in enumerate(img_files):
            if j % 500 == 0 and j > 0:
                print(f"  Processed {j} images in class {class_name}...")
                
            img_path = os.path.join(class_dir, img_name)
            img = cv2.imread(img_path)
            if img is None: continue
                
            img = cv2.flip(img, 1) # Mirror flip
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Extract features
            lm_features = process_landmarks(img_rgb)
            
            # Resize image for CNN
            img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
            
            images.append(img_resized)
            landmarks.append(lm_features)
            labels.append(class_name)
            
        print(f"  Finished class {class_name} in {time.time() - start_time:.2f}s")

    print("Normalizing images...")
    images = np.array(images) / 255.0 # Normalize pixel values
    landmarks = np.array(landmarks)
    labels = np.array(labels)
    print(f"Total images loaded: {len(images)}")
    
    print("Saving extracted data to cache...")
    np.save('images.npy', images)
    np.save('landmarks.npy', landmarks)
    np.save('labels.npy', labels)

# 2. Label Encoding
le = LabelEncoder()
y = le.fit_transform(labels)
num_classes = len(classes)

# Save the label encoder mapping for the app
np.save('classes.npy', le.classes_)
print(f"Saved class mapping to classes.npy")

# 3. Train/Test Split
print("Splitting dataset...")
X_img_train, X_img_test, X_lm_train, X_lm_test, y_train, y_test = train_test_split(
    images, landmarks, y, test_size=0.2, random_state=42
)
print(f"Training on {len(X_img_train)} samples, testing on {len(X_img_test)} samples")

# 4. Model Architectures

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
    # Existing architecture logic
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

def build_hybrid():
    # Image Branch
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name='image_input')
    x = layers.Conv2D(32, (3, 3), activation='relu')(img_input)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Conv2D(64, (3, 3), activation='relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation='relu')(x)
    
    # Landmark Branch
    lm_input = layers.Input(shape=(42,), name='landmark_input')
    y = layers.Dense(128, activation='relu')(lm_input)
    y = layers.Dense(64, activation='relu')(y)
    
    # Fusion
    combined = layers.concatenate([x, y])
    z = layers.Dense(256, activation='relu')(combined)
    z = layers.Dropout(0.5)(z)
    output = layers.Dense(num_classes, activation='softmax', name='output')(z)
    
    model = models.Model(inputs=[img_input, lm_input], outputs=output)
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


# 5. Training
early_stop = callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)

print("\n--- Training CNN ---")
cnn_model = build_cnn()
cnn_model.summary()
cnn_model.fit(X_img_train, y_train, validation_data=(X_img_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[early_stop])
cnn_model.save('model_cnn.h5')

print("\n--- Training MLP (Landmarks) ---")
mlp_model = build_mlp()
mlp_model.summary()
mlp_model.fit(X_lm_train, y_train, validation_data=(X_lm_test, y_test), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[early_stop])
mlp_model.save('model_mlp.h5')

print("\n--- Training Hybrid Model ---")
hybrid_model = build_hybrid()
hybrid_model.summary()
hybrid_model.fit(
    {'image_input': X_img_train, 'landmark_input': X_lm_train}, y_train,
    validation_data=({'image_input': X_img_test, 'landmark_input': X_lm_test}, y_test),
    epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[early_stop]
)
hybrid_model.save('model_hybrid.h5')



print("\nTraining Complete. All models saved.")

