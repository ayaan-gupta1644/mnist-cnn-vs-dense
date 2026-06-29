# Core Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models

# Data & Visualization
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Real Image predicting library
from PIL import Image

#Reproducibilty
tf.random.set_seed(42)
np.random.seed(42)
print("TF version:", tf.__version__)

# Load the Dataset
(X_train, y_train), (X_test, y_test) = \
keras.datasets.mnist.load_data()

# Inspect
print("Train images:", X_train.shape)
print("Train labels:", y_train.shape)
print("Test images: ", X_test.shape)
print("Dtype:       ",X_train.dtype)
print("Min/Max:     ", X_train.min(), X_train.max())
print("Classes:     ", np.unique(y_train))

# Count samples per class
import collections
counter=collections.Counter(y_train)
classes=sorted(counter.keys())
counts=[counter[c] for c in classes]

plt.bar(classes, counts, color='#7C6AF7')
plt.title("Training Set - Class Distribution"); plt.show()

# Show one sample from each class
fig,axes=plt.subplots(2,5,figsize=(12,5))
for digit in range(10):
    idx=np.where(y_train==digit)[0][0]
    ax=axes[digit//5][digit%5]
    ax.imshow(X_train[idx], cmap="gray")
    ax.set_title(f"Digit {digit}", fontsize=14)
    ax.axis("off")
plt.show()

# Pixel heatmap of one digit
sns.heatmap(X_train[7], annot=False, cmap="Blues",
            vmin=0, vmax=255, linewidths=0.3)
plt.show()

# Before: pixels are 0-255 uint8
print(X_train.min(), X_train.max())

# Normalise to float32 [0,1]
X_train=X_train.astype("float32")/255.0
X_test=X_test.astype("float32")/255.0

# After: pixels are 0.0-1.0 float32
print(X_train.min(), X_train.max())

# Zero mean variant (centres at 0)
mean=float(X_train.mean())
std=float(X_train.std())
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

# CNN - needs (h, w, channels)
X_train_cnn = X_train.reshape(-1, 28,28,1)
X_test_cnn  = X_test.reshape(-1, 28,28,1)
print(X_train_cnn.shape)  # (60000, 28, 28, 1)

# CNN Architecture
model = keras.Sequential([

    # CONV BLOCK 1
    layers.Conv2D(32, (3,3), activation="relu",
             input_shape=(28,28,1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),  # 28→14

    # CONV BLOCK 2
    layers.Conv2D(64, (3,3), activation="relu"),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2,2)),  # 14→6

    # DENSE HEAD
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(10, activation="softmax")
])

# Standard compile
model.compile(
    optimizer = "adam",
    loss      = "sparse_categorical_crossentropy",
    metrics   = ["accuracy"]
)

# With custom learning rate
opt = keras.optimizers.Adam(learning_rate=1e-3)
model.compile(optimizer=opt,
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"])

# Callbacks
callbacks = [
    # Stop early if val_loss stops improving
    keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5,
        restore_best_weights=True),

    # Reduce LR when stuck
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5,
        patience=3, min_lr=1e-6),

    # Save best checkpoint
    keras.callbacks.ModelCheckpoint(
        "best_mnist.h5",
        monitor="val_accuracy", save_best_only=True)
]

# Train
history = model.fit(
    X_train_cnn, y_train,
    epochs           = 30,
    batch_size       = 128,
    validation_split = 0.15,  # 15% of train for val
    callbacks        = callbacks
)

# Plot accuracy & loss curves
fig, (ax1, ax2) = plt.subplots(1,2, figsize=(14,5))

ax1.plot(history.history["accuracy"],    label="Train")
ax1.plot(history.history["val_accuracy"], label="Val")
ax1.set_title("Model Accuracy"); ax1.legend()

ax2.plot(history.history["loss"],     label="Train")
ax2.plot(history.history["val_loss"],  label="Val")
ax2.set_title("Model Loss"); ax2.legend(); plt.show()

# Final evaluation on held-out test set
test_loss, test_acc = model.evaluate(X_test_cnn, y_test, verbose=0)
print(f"Test Loss:     {test_loss:.4f}")
print(f"Test Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")

# Predict probabilities for all test images
y_pred_probs = model.predict(X_test_cnn)
y_pred       = np.argmax(y_pred_probs, axis=1)

# Inspect one prediction
idx = 42
print("True:  ", y_test[idx])
print("Pred:  ", y_pred[idx])
print("Probs: ", np.round(y_pred_probs[idx], 3))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

sns.heatmap(cm, annot=True, fmt="d",
           cmap="Blues", xticklabels=range(10),
           yticklabels=range(10))

# Classification Report
print(classification_report(y_test, y_pred,
       target_names=["Digit "+str(i) for i in range(10)]))

# Find misclassified images
wrong_idx = np.where(y_pred != y_test)[0]
print(f"Misclassified: {len(wrong_idx)} / {len(y_test)} ({len(wrong_idx)/len(y_test)*100:.2f}%)")

# Plot 20 wrong predictions
fig, axes = plt.subplots(4, 5, figsize=(14,12))
for i, ax in enumerate(axes.flatten()):
    idx = wrong_idx[i]
    ax.imshow(X_test[idx], cmap="gray")
    ax.set_title(f"True:{y_test[idx]}  Pred:{y_pred[idx]}", color="red")
    ax.axis("off")
plt.show()

# Confidence of predictions
correct_mask = (y_pred == y_test)
conf_correct = y_pred_probs[correct_mask].max(axis=1)
conf_wrong   = y_pred_probs[~correct_mask].max(axis=1)

plt.hist(conf_correct, bins=50, alpha=0.7, label="Correct", color="#34D399")
plt.hist(conf_wrong,   bins=50, alpha=0.7, label="Wrong",   color="#F87171")
plt.xlabel("Max softmax probability"); plt.legend(); plt.show()

# Per-class accuracy
for digit in range(10): 
    mask = (y_test == digit)
    acc  = (y_pred[mask] == digit).mean()
    print(f"Digit {digit}: {acc:.3f}")

# Saving the entire model
model.save("mnist_model_cnn.h5")

# Predicting on a real image
img = Image.open("my_digit.png").convert("L")
img = img.resize((28,28))

# Process as a normal NumPy array
arr = np.array(img) / 255.0
arr = (arr - mean) / std
arr = arr.reshape(1, 28, 28).astype(np.float32)

# Call the model directly (Bypasses .predict engine completely)
# This uses eager execution mode and avoids the "unknown rank" bug entirely
probs = model(arr, training=False).numpy()

# 3. Extract output
pred = np.argmax(probs)
print(f"Predicted: {pred} ({probs.max()*100:.1f}% confidence)")