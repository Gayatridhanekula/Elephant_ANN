
import tensorflow as tf
import json
import os

# Import the prepared elephant datasets
from preprocess import train_ds, val_ds, test_ds

print("\n====================================")
print("ELEPHANT TYPE IDENTIFICATION - ANN")
print("====================================")

# Create folders to save model and results
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Build Artificial Neural Network
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    # Reduce image size for ANN processing
    tf.keras.layers.Resizing(32, 32),

    # Normalize pixel values
    tf.keras.layers.Rescaling(1.0 / 255),

    # Convert images into a one-dimensional array
    tf.keras.layers.Flatten(),

    # Hidden layers
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),

    # Output layer: African or Asian
    tf.keras.layers.Dense(1, activation="sigmoid")
])

# Compile the model
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

# Display ANN architecture
print("\nANN MODEL ARCHITECTURE:")
model.summary()

# Train the ANN model
print("\nStarting ANN Training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

# Evaluate model using test dataset
print("\nEvaluating ANN Model...")

test_loss, test_accuracy = model.evaluate(test_ds)

# Save trained model
model.save("models/ann_model.keras")

# Save training results
results = {
    "model": "Artificial Neural Network",
    "test_loss": float(test_loss),
    "test_accuracy": float(test_accuracy),
    "epochs": 10,
    "classes": ["African", "Asian"]
}

with open("results/ann_results.json", "w") as file:
    json.dump(results, file, indent=4)

# Display final results
print("\n====================================")
print("ANN TRAINING COMPLETED")
print("====================================")

print("Test Loss:", round(test_loss, 4))
print("Test Accuracy:", round(test_accuracy * 100, 2), "%")

print("\nModel saved: models/ann_model.keras")
print("Results saved: results/ann_results.json")

print("\nANN model executed successfully!")
