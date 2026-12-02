
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

# ==========================================================
# ELEPHANT TYPE IDENTIFICATION USING ANN
# PYTORCH IMPLEMENTATION
# ==========================================================

print("=" * 65)
print("ELEPHANT TYPE IDENTIFICATION USING PYTORCH ANN")
print("=" * 65)

# ==========================================================
# PROJECT PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(BASE_DIR, "dataset")
TRAIN_PATH = os.path.join(DATASET_PATH, "train")
TEST_PATH = os.path.join(DATASET_PATH, "test")

GRAPHS_PATH = os.path.join(BASE_DIR, "graphs")
MODEL_PATH = os.path.join(BASE_DIR, "ann_implementation.pth")

os.makedirs(GRAPHS_PATH, exist_ok=True)

# ==========================================================
# CONFIGURATION
# ==========================================================

IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

CLASS_NAMES = ["African", "Asian"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("\nDevice:", DEVICE)
print("Project directory:", BASE_DIR)
print("Dataset directory:", DATASET_PATH)

# ==========================================================
# CHECK DATASET FOLDERS
# ==========================================================

print("\nChecking Dataset Folders...")

required_folders = [
    TRAIN_PATH,
    TEST_PATH,
    os.path.join(TRAIN_PATH, "African"),
    os.path.join(TRAIN_PATH, "Asian"),
    os.path.join(TEST_PATH, "African"),
    os.path.join(TEST_PATH, "Asian")
]

for folder in required_folders:
    if not os.path.isdir(folder):
        raise FileNotFoundError(
            f"Required dataset folder not found:\n{folder}"
        )

print("All dataset folders found successfully!")

# ==========================================================
# IMAGE TRANSFORMATION
# ==========================================================

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# ==========================================================
# LOAD DATASET
# ==========================================================

print("\nLoading Elephant Dataset...")

full_train_data = datasets.ImageFolder(
    TRAIN_PATH,
    transform=transform
)

test_data = datasets.ImageFolder(
    TEST_PATH,
    transform=transform
)

if full_train_data.classes != CLASS_NAMES:
    raise ValueError(
        f"Training classes should be {CLASS_NAMES}, "
        f"but found {full_train_data.classes}"
    )

if test_data.classes != CLASS_NAMES:
    raise ValueError(
        f"Testing classes should be {CLASS_NAMES}, "
        f"but found {test_data.classes}"
    )

# ==========================================================
# DATASET DETAILS
# ==========================================================

print("\nDATASET DETAILS")
print("-" * 45)

print("Classes:", full_train_data.classes)
print("Total training images:", len(full_train_data))
print("Total testing images:", len(test_data))

for class_name, class_index in full_train_data.class_to_idx.items():

    class_count = full_train_data.targets.count(class_index)

    print(f"{class_name} training images: {class_count}")

for class_name, class_index in test_data.class_to_idx.items():

    class_count = test_data.targets.count(class_index)

    print(f"{class_name} testing images: {class_count}")

# ==========================================================
# TRAINING AND VALIDATION SPLIT
# ==========================================================

train_size = int(0.8 * len(full_train_data))
validation_size = len(full_train_data) - train_size

train_data, validation_data = random_split(
    full_train_data,
    [train_size, validation_size],
    generator=torch.Generator().manual_seed(42)
)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_loader = DataLoader(
    validation_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDATA SPLIT")
print("-" * 45)
print("Training images:", len(train_data))
print("Validation images:", len(validation_data))
print("Testing images:", len(test_data))

# ==========================================================
# ANN MODEL ARCHITECTURE
# ==========================================================

class ElephantANN(nn.Module):

    def __init__(self):
        super(ElephantANN, self).__init__()

        self.network = nn.Sequential(

            nn.Flatten(),

            nn.Linear(IMAGE_SIZE * IMAGE_SIZE * 3, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 2)
        )

    def forward(self, x):
        return self.network(x)


ann_model = ElephantANN().to(DEVICE)

print("\nANN MODEL ARCHITECTURE")
print("-" * 45)
print(ann_model)

# ==========================================================
# LOSS FUNCTION AND OPTIMIZER
# ==========================================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    ann_model.parameters(),
    lr=LEARNING_RATE
)

# ==========================================================
# LIVE TRAINING GRAPHS
# ==========================================================

plt.ion()

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

fig.suptitle(
    "ELEPHANT TYPE IDENTIFICATION - ANN LIVE TRAINING"
)

plt.show(block=False)

epochs_list = []

train_accuracies = []
validation_accuracies = []

train_losses = []
validation_losses = []

# ==========================================================
# ANN TRAINING
# ==========================================================

print("\nSTARTING ANN TRAINING...")
print("=" * 65)

for epoch in range(EPOCHS):

    ann_model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    # ------------------------------------------------------
    # TRAINING PHASE
    # ------------------------------------------------------

    for batch_index, (images, labels) in enumerate(train_loader):

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = ann_model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_index + 1) % 5 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Batch {batch_index + 1}/{len(train_loader)} | "
                f"Loss: {loss.item():.4f}",
                flush=True
            )

    train_loss = running_loss / total
    train_accuracy = correct / total

    # ------------------------------------------------------
    # VALIDATION PHASE
    # ------------------------------------------------------

    ann_model.eval()

    validation_loss_total = 0.0
    validation_correct = 0
    validation_total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = ann_model(images)

            loss = criterion(outputs, labels)

            validation_loss_total += (
                loss.item() * images.size(0)
            )

            _, predicted = torch.max(outputs, 1)

            validation_total += labels.size(0)

            validation_correct += (
                predicted == labels
            ).sum().item()

    validation_loss = (
        validation_loss_total / validation_total
    )

    validation_accuracy = (
        validation_correct / validation_total
    )

    # ------------------------------------------------------
    # DISPLAY EPOCH RESULTS
    # ------------------------------------------------------

    print("\n" + "=" * 55)
    print(f"ANN EPOCH [{epoch + 1}/{EPOCHS}]")

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy * 100:.2f}%")

    print(f"Validation Loss: {validation_loss:.4f}")
    print(
        f"Validation Accuracy: "
        f"{validation_accuracy * 100:.2f}%"
    )

    print("=" * 55)

    epochs_list.append(epoch + 1)

    train_losses.append(train_loss)
    train_accuracies.append(train_accuracy)

    validation_losses.append(validation_loss)
    validation_accuracies.append(validation_accuracy)

    # ------------------------------------------------------
    # LIVE ACCURACY GRAPH
    # ------------------------------------------------------

    axes[0].clear()

    axes[0].plot(
        epochs_list,
        np.array(train_accuracies) * 100,
        marker="o",
        label="Training Accuracy"
    )

    axes[0].plot(
        epochs_list,
        np.array(validation_accuracies) * 100,
        marker="o",
        label="Validation Accuracy"
    )

    axes[0].set_title("ANN Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(True)

    # ------------------------------------------------------
    # LIVE LOSS GRAPH
    # ------------------------------------------------------

    axes[1].clear()

    axes[1].plot(
        epochs_list,
        train_losses,
        marker="o",
        label="Training Loss"
    )

    axes[1].plot(
        epochs_list,
        validation_losses,
        marker="o",
        label="Validation Loss"
    )

    axes[1].set_title("ANN Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()

    fig.canvas.draw()
    fig.canvas.flush_events()

    plt.pause(0.1)

# ==========================================================
# FINAL TEST EVALUATION
# ==========================================================

print("\nEvaluating ANN on Test Dataset...")

ann_model.eval()

test_loss_total = 0.0
test_correct = 0
test_total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = ann_model(images)

        loss = criterion(outputs, labels)

        test_loss_total += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        test_total += labels.size(0)

        test_correct += (
            predicted == labels
        ).sum().item()

test_loss = test_loss_total / test_total
test_accuracy = test_correct / test_total

# ==========================================================
# FINAL ANN RESULTS
# ==========================================================

print("\n" + "=" * 65)
print("ANN FINAL RESULTS")
print("=" * 65)

print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# ==========================================================
# SAVE PYTORCH MODEL
# ==========================================================

torch.save(
    ann_model.state_dict(),
    MODEL_PATH
)

print("\nANN Model Saved:", MODEL_PATH)

# ==========================================================
# SAVE LIVE TRAINING GRAPH
# ==========================================================

graph_file = os.path.join(
    GRAPHS_PATH,
    "ann_live_training_graph.png"
)

fig.savefig(
    graph_file,
    dpi=300,
    bbox_inches="tight"
)

print("ANN Graph Saved:", graph_file)

# ==========================================================
# SAVE TRAINING HISTORY
# ==========================================================

history_file = os.path.join(
    GRAPHS_PATH,
    "ann_history.npz"
)

np.savez(
    history_file,
    accuracy=train_accuracies,
    val_accuracy=validation_accuracies,
    loss=train_losses,
    val_loss=validation_losses,
    test_accuracy=test_accuracy,
    test_loss=test_loss
)

print("ANN History Saved:", history_file)

# ==========================================================
# DISPLAY FINAL GRAPH
# ==========================================================

plt.ioff()
plt.show()

# ==========================================================
# COMPLETION
# ==========================================================

print("\n" + "=" * 65)
print("ELEPHANT ANN EXECUTION COMPLETED SUCCESSFULLY")
print("=" * 65)


