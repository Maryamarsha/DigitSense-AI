import torch
import mlflow
import mlflow.pytorch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from mnist_data import get_data_loaders


# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Load best checkpoint information
checkpoint = torch.load(
    "mnist_models/best_model.pth",
    map_location="cpu",
    weights_only=True
)

print("Loading best MNIST model from MLflow...")

model = mlflow.pytorch.load_model(
    checkpoint["model_uri"]
)

print("Model loaded successfully!")

print("Best Run:", checkpoint["run_number"])
print("Hidden Size:", checkpoint["hidden_size"])
print("Learning Rate:", checkpoint["learning_rate"])
print("Best Epoch:", checkpoint["epoch"])


# Load test dataset
_, _, test_loader = get_data_loaders()

all_predictions = []
all_labels = []
all_images = []
all_confidences = []


# Model evaluation
print("\nEvaluating 10,000 test images...")

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, predictions = torch.max(
            probabilities, dim=1
        )

        all_predictions.extend(
            predictions.tolist()
        )

        all_labels.extend(labels.tolist())

        all_images.extend(images.numpy())

        all_confidences.extend(
            confidence.tolist()
        )


# Calculate metrics
accuracy = accuracy_score(
    all_labels, all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)


# Correct and incorrect predictions
correct = sum(
    a == b
    for a, b in zip(all_labels, all_predictions)
)

incorrect = len(all_labels) - correct


# Display results
print("\n" + "=" * 55)
print("DIGITSENSE AI - MNIST FINAL RESULTS")
print("=" * 55)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")

print("Total Images:", len(all_labels))
print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)


# Save metrics
metrics = {
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1 Score": f1 * 100
}

pd.DataFrame([metrics]).to_csv(
    "mnist_results/test_metrics.csv",
    index=False
)


# Classification report
print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        digits=4,
        zero_division=0
    )
)

report = classification_report(
    all_labels,
    all_predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    "mnist_results/classification_report.csv"
)


# Save predictions
predictions_df = pd.DataFrame({

    "Actual": all_labels,

    "Predicted": all_predictions,

    "Confidence": [
        c * 100 for c in all_confidences
    ]

})

predictions_df.to_csv(
    "mnist_results/predictions.csv",
    index=False
)


# Graph 1 - Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=range(10)
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    linewidths=0.5
)

plt.title(
    "DigitSense AI - MNIST Confusion Matrix",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.tight_layout()

plt.savefig(
    "mnist_results/confusion_matrix.png",
    dpi=180
)

plt.close()


# Graph 2 - Performance metrics
plt.figure(figsize=(10, 6))

colors = [
    "#7C3AED",
    "#14B8A6",
    "#F59E0B",
    "#EC4899"
]

bars = plt.bar(
    list(metrics.keys()),
    list(metrics.values()),
    color=colors,
    width=0.6
)

plt.ylim(0, 110)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center",
        fontweight="bold"
    )

plt.title(
    "MNIST Model Performance",
    fontsize=16,
    fontweight="bold"
)

plt.ylabel("Percentage (%)")

plt.tight_layout()

plt.savefig(
    "mnist_results/performance_metrics.png",
    dpi=180
)

plt.close()


# Graph 3 - Individual digit accuracy
digit_accuracy = (
    cm.diagonal() / cm.sum(axis=1)
) * 100

plt.figure(figsize=(12, 6))

bars = plt.bar(
    range(10),
    digit_accuracy,
    color="#8B5CF6"
)

plt.xticks(range(10))
plt.ylim(0, 112)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.1f}%",
        ha="center",
        fontweight="bold"
    )

plt.title(
    "Recognition Accuracy by Digit",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Digit")
plt.ylabel("Accuracy (%)")

plt.tight_layout()

plt.savefig(
    "mnist_results/digit_accuracy.png",
    dpi=180
)

plt.close()


# Graph 4 - Sample predictions
plt.figure(figsize=(13, 10))

for i in range(20):

    plt.subplot(4, 5, i + 1)

    plt.imshow(
        all_images[i].reshape(28, 28),
        cmap="gray"
    )

    color = (
        "green"
        if all_predictions[i] == all_labels[i]
        else "red"
    )

    plt.title(
        f"Actual: {all_labels[i]} | "
        f"Pred: {all_predictions[i]}",
        color=color,
        fontsize=10
    )

    plt.axis("off")

plt.suptitle(
    "DigitSense AI - MNIST Predictions",
    fontsize=18,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "mnist_results/sample_predictions.png",
    dpi=180
)

plt.close()


# Graph 5 - Incorrect predictions
wrong_indices = [

    i for i in range(len(all_labels))

    if all_labels[i] != all_predictions[i]

]

plt.figure(figsize=(12, 8))

for position, index in enumerate(
    wrong_indices[:15]
):

    plt.subplot(3, 5, position + 1)

    plt.imshow(
        all_images[index].reshape(28, 28),
        cmap="gray"
    )

    plt.title(
        f"Actual: {all_labels[index]} | "
        f"Pred: {all_predictions[index]}",
        color="red",
        fontsize=10
    )

    plt.axis("off")

plt.suptitle(
    "Misclassified Digits",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "mnist_results/incorrect_predictions.png",
    dpi=180
)

plt.close()


# Graph 6 - Experiment comparison
experiments = pd.read_csv(
    "mnist_results/experiment_results.csv"
)

plt.figure(figsize=(11, 6))

colors = [

    "#14B8A6"
    if run == checkpoint["run_number"]
    else "#8B5CF6"

    for run in experiments["Run"]

]

bars = plt.bar(
    experiments["Run"],
    experiments["Validation Accuracy"],
    color=colors
)

plt.ylim(
    experiments["Validation Accuracy"].min() - 1,
    100
)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.05,
        f"{height:.2f}%",
        ha="center",
        fontweight="bold"
    )

plt.title(
    "MNIST Hyperparameter Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Experiment")
plt.ylabel("Best Validation Accuracy (%)")

plt.tight_layout()

plt.savefig(
    "mnist_results/experiment_comparison.png",
    dpi=180
)

plt.close()


# Log results in MLflow
with mlflow.start_run(
    run_id=checkpoint["run_id"]
):

    mlflow.log_metrics({

        "test_accuracy": accuracy * 100,

        "test_precision": precision * 100,

        "test_recall": recall * 100,

        "test_f1_score": f1 * 100,

        "correct_predictions": correct,

        "incorrect_predictions": incorrect

    })

    files = [

        "confusion_matrix.png",
        "performance_metrics.png",
        "digit_accuracy.png",
        "sample_predictions.png",
        "incorrect_predictions.png",
        "experiment_comparison.png",
        "classification_report.csv",
        "test_metrics.csv",
        "predictions.csv",
        "experiment_results.csv"

    ]

    for file in files:

        mlflow.log_artifact(
            f"mnist_results/{file}",
            artifact_path="evaluation"
        )


print("\n" + "=" * 55)

print("MNIST EVALUATION COMPLETED SUCCESSFULLY!")

print("All graphs saved successfully!")

print("All CSV reports saved successfully!")

print("Final metrics logged in MLflow!")

print("=" * 55)