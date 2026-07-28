# Maize (Corn) Leaf Disease Detection using CNN
# ------------------------------------------------
# This script trains a CNN to classify maize leaf diseases.
# Features:
# - Train/validation split
# - Data augmentation
# - Normalization
# - Improved CNN with Dropout & BatchNorm
# - EarlyStopping & ModelCheckpoint
# - Training plots, confusion matrix, classification report
# - Prediction function for single image
#
# Explanations:
# - CNNs are used for image tasks because they learn spatial hierarchies and local patterns (edges, textures, shapes) efficiently.
# - Softmax is used in the output layer for multi-class classification, converting logits to class probabilities.
# - Normalization (scaling pixel values) helps the model converge faster and improves stability.
# - Overfitting is handled by Dropout, BatchNormalization, data augmentation, and EarlyStopping.

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# Set dataset directory
DATASET_DIR = "data"  # Change if your dataset folder is named differently
IMG_SIZE = (128, 128)  # Adjusted to match app.py
BATCH_SIZE = 32
EPOCHS = 20  # Increased for better accuracy with new data
SEED = 42

# 1. Prepare train-validation split
# ----------------------------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

# Get class names
class_names = train_ds.class_names
num_classes = len(class_names)
print("Classes:", class_names)

# 2. Data augmentation
# ---------------------
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.2),
])

# 3. Image normalization is handled by Rescaling layer

# 4. Improved CNN architecture
# ----------------------------
def build_model(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        data_augmentation,  # Data augmentation
        layers.Rescaling(1./255),  # Normalization
        layers.Conv2D(32, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, (3,3), padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),  # Dropout to prevent overfitting
        layers.Dense(num_classes, activation='softmax')  # Softmax for multi-class
    ])
    return model

model = build_model(input_shape=IMG_SIZE + (3,), num_classes=num_classes)
model.summary()

# 5. Compile model
# -----------------
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# 6. Callbacks: EarlyStopping & ModelCheckpoint
# ---------------------------------------------
early_stop = callbacks.EarlyStopping(
    monitor='val_loss',
    patience=7,  # Increased patience
    restore_best_weights=True
)
checkpoint = callbacks.ModelCheckpoint(
    'maize_model.h5',  # Save directly as maize_model.h5
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

# 7. Prefetch for performance
# ---------------------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# 8. Train the model
# -------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[early_stop, checkpoint]
)

# 9. Plot training & validation accuracy/loss
# -------------------------------------------
# def plot_history(history):
#     acc = history.history['accuracy']
#     val_acc = history.history['val_accuracy']
#     loss = history.history['loss']
#     val_loss = history.history['val_loss']
#     epochs_range = range(1, len(acc)+1)

#     plt.figure(figsize=(12,5))
#     plt.subplot(1,2,1)
#     plt.plot(epochs_range, acc, label='Train Acc')
#     plt.plot(epochs_range, val_acc, label='Val Acc')
#     plt.legend()
#     plt.title('Accuracy')

#     plt.subplot(1,2,2)
#     plt.plot(epochs_range, loss, label='Train Loss')
#     plt.plot(epochs_range, val_loss, label='Val Loss')
#     plt.legend()
#     plt.title('Loss')
#     plt.show()

# plot_history(history)

# 10. Confusion matrix & 11. Classification report
# ------------------------------------------------
# def evaluate_model(model, val_ds, class_names):
#     # Get true labels and predictions
#     y_true = []
#     y_pred = []
#     for images, labels in val_ds:
#         preds = model.predict(images)
#         y_true.extend(labels.numpy())
#         y_pred.extend(np.argmax(preds, axis=1))
#     cm = confusion_matrix(y_true, y_pred)
#     cr = classification_report(y_true, y_pred, target_names=class_names)

#     # Plot confusion matrix
#     plt.figure(figsize=(8,6))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
#     plt.xlabel('Predicted')
#     plt.ylabel('True')
#     plt.title('Confusion Matrix')
#     plt.show()

#     print('Classification Report:')
#     print(cr)

# evaluate_model(model, val_ds, class_names)

# 12. Save trained model as .h5
# -----------------------------
model.save('maize_model.h5')
print('Model saved as maize_model.h5')

# 13. Prediction function for single image
# ----------------------------------------
from tensorflow.keras.utils import load_img, img_to_array
def predict_image(model, img_path, class_names):
    """
    Predict the class of a single image file.
    Args:
        model: Trained Keras model
        img_path: Path to image file
        class_names: List of class names
    Returns:
        Predicted class label
    """
    img = load_img(img_path, target_size=IMG_SIZE)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize
    preds = model.predict(img_array)
    pred_idx = np.argmax(preds, axis=1)[0]
    pred_label = class_names[pred_idx]
    print(f"Predicted: {pred_label} (confidence: {preds[0][pred_idx]:.2f})")
    return pred_label

# Example usage:
# predict_image(model, 'path/to/image.jpg', class_names)

# 14. Comments are provided above each block for clarity