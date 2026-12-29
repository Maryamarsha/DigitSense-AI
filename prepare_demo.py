import torch
import numpy as np
import pandas as pd

from mnist_data import get_data_loaders
from mnist_model import MNISTClassifier


# Load best model
checkpoint = torch.load(
    "mnist_models/best_model.pth",
    map_location="cpu",
    weights_only=True
)

model = MNISTClassifier(
    hidden_size=checkpoint["hidden_size"]
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Best MNIST model loaded successfully!")


# Load test dataset
_, _, test_loader = get_data_loaders()

all_images = []
all_labels = []
all_predictions = []


# Verify predictions
with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_images.append(
            images.reshape(-1, 28, 28).numpy()
        )

        all_labels.extend(labels.tolist())

        all_predictions.extend(
            predictions.tolist()
        )


# Convert to NumPy
all_images = np.concatenate(all_images)

all_labels = np.array(all_labels)

all_predictions = np.array(all_predictions)


# Compare with previous evaluation
saved_results = pd.read_csv(
    "mnist_results/predictions.csv"
)

assert np.array_equal(
    all_labels,
    saved_results["Actual"].to_numpy()
)

assert np.array_equal(
    all_predictions,
    saved_results["Predicted"].to_numpy()
)

print("All 10,000 predictions verified!")


# Select 20 random samples of each digit
rng = np.random.default_rng(42)

selected_indices = []

for digit in range(10):

    indices = np.where(
        all_labels == digit
    )[0]

    selected = rng.choice(
        indices,
        size=20,
        replace=False
    )

    selected_indices.extend(selected)


# Save game dataset
np.savez_compressed(
    "mnist_results/game_samples.npz",

    images=(
        all_images[selected_indices] * 255
    ).round().astype(np.uint8),

    labels=all_labels[selected_indices]
)

print("200 game images saved successfully!")
print("Website dataset preparation completed!")
