
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import cv2 
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

DATA_DIR = r'C:\Users\User\Desktop\BrainStrokeProject\data'

# Define model and training parameters
IMG_HEIGHT = 150
IMG_WIDTH = 150
BATCH_SIZE = 32
EPOCHS = 25 
VALIDATION_SPLIT = 0.2 

# Class names must match the folder names
CLASSES = ['NORMAL', 'Hemorrhagic']


# ==============================================================================
# 2. DATA LOADING AND PREPROCESSING
# ==============================================================================

def load_and_preprocess_data(data_dir, classes, img_height, img_width):
    """
    Loads images from disk, resizes them, normalizes them, and creates labels.
    """
    print("Loading image data...")
    all_image_paths = []
    all_labels = []

    for idx, class_name in enumerate(classes):
        class_path = os.path.join(data_dir, class_name)
        # Use glob to find all image files recursively within the class folder
        image_paths = glob.glob(os.path.join(class_path, '**', '*.jpg'), recursive=True)
        all_image_paths.extend(image_paths)
        all_labels.extend([idx] * len(image_paths))
        print(f"Found {len(image_paths)} images for class: {class_name}")

    images = []
    labels = []

    for i, image_path in enumerate(all_image_paths):
        # Print progress
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(all_image_paths)} images")

        # Load image
        try:
            image = cv2.imread(image_path)
            # OpenCV loads images in BGR format, convert it to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # Resize image
            image = cv2.resize(image, (img_height, img_width))
            images.append(image)
            labels.append(all_labels[i])
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")

    # Convert lists to NumPy arrays
    images = np.array(images, dtype='float32')
    labels = np.array(labels)

    # Normalize pixel values to be between 0 and 1
    images /= 255.0
    
    print("\nData loading complete.")
    return images, labels

# Load the data
X, y = load_and_preprocess_data(DATA_DIR, CLASSES, IMG_HEIGHT, IMG_WIDTH)

# Split the data into training and validation sets
print(f"\nSplitting data into {1-VALIDATION_SPLIT:.0%} training and {VALIDATION_SPLIT:.0%} validation...")
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=VALIDATION_SPLIT,
    random_state=42, # for reproducibility
    stratify=y # Ensures the class distribution is the same in train and validation sets
)

print(f"Training data shape: {X_train.shape}")
print(f"Training labels shape: {y_train.shape}")
print(f"Validation data shape: {X_val.shape}")
print(f"Validation labels shape: {y_val.shape}")

# ==============================================================================
# 3. BUILD THE MODEL (USING TRANSFER LEARNING)
# ==============================================================================
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D

print("\nBuilding the model with Transfer Learning (MobileNetV2)...")

# Load the base MobileNetV2 model, pre-trained on ImageNet.
# include_top=False means we don't include the final classification layer.
base_model = MobileNetV2(
    input_shape=(IMG_HEIGHT, IMG_WIDTH, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze the base model. This is critical!
# We don't want to re-train the expert layers, just use their features.
base_model.trainable = False

# Create our new model on top
model = Sequential([
    base_model, # The expert feature extractor
    GlobalAveragePooling2D(), # A layer to average the features
    Dropout(0.5), # Add dropout for regularization
    Dense(256, activation='relu'), # A new dense layer for our specific task
    Dense(1, activation='sigmoid') # The final output layer
])

# Print a summary of the new model architecture
model.summary()


# ==============================================================================
# 4. COMPILE AND TRAIN THE MODEL (with Callbacks)
# ==============================================================================
print("\nCompiling the model...")
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])


early_stopping = EarlyStopping(
    monitor='val_loss',      # Monitor the validation loss
    patience=5,              # Stop if it doesn't improve for 5 epochs
    restore_best_weights=True # Go back to the best version of the model
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',      # Monitor the validation loss
    factor=0.2,              # Reduce learning rate by a factor of 0.2 (80% reduction)
    patience=2,              # Reduce if it doesn't improve for 2 epochs
    min_lr=0.00001           # Don't let the learning rate get too small
)

callbacks = [early_stopping, reduce_lr]
# Data Augmentation (same as before)
datagen = ImageDataGenerator(...) # Your existing ImageDataGenerator

print("\nStarting model training with callbacks...")
history = model.fit(
    datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    epochs=50, # We can increase epochs now, EarlyStopping will handle it
    validation_data=(X_val, y_val),
    steps_per_epoch=len(X_train) // BATCH_SIZE,
    callbacks=callbacks # <-- Pass the callbacks here
)
print("\nTraining complete.")

# ==============================================================================
# 5. SAVE THE MODEL AND VISUALIZE RESULTS
# ==============================================================================

# Save the trained model for future use
model_filename = 'brain_stroke_detection_cnn.h5'
model.save(model_filename)
print(f"\nModel saved successfully as '{model_filename}'")


# Plot training & validation accuracy and loss
def plot_history(history):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs_range = range(len(acc))

    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label='Training Accuracy')
    plt.plot(epochs_range, val_acc, label='Validation Accuracy')
    plt.legend(loc='lower right')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label='Training Loss')
    plt.plot(epochs_range, val_loss, label='Validation Loss')
    plt.legend(loc='upper right')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.suptitle('Model Training History', fontsize=16)
    plt.show()

plot_history(history)