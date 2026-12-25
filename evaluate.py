import torch
import mlflow
import mlflow.pytorch
import pandas as pd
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

from data_loader import get_data_loaders


# Configure MLflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Read experiment results
experiments = pd.read_csv(
    "results/experiment_results.csv"
)

# Select best experiment
best = experiments.sort_values(
    ["Validation Accuracy", "Validation Loss"],
    ascending=[False, True]
).iloc[0]

print("Loading best model from MLflow...")

model = mlflow.pytorch.load_model(
    best["Model URI"]
)

print("Model loaded successfully!")

# Load testing data
train_loader, val_loader, test_loader = get_data_loaders()

all_predictions = []
all_labels = []
all_images = []
all_confidences = []

# Make predictions
with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, predictions = torch.max(
            probabilities, dim=1
        )

        all_predictions.extend(predictions.tolist())

        all_labels.extend(labels.tolist())

        all_images.extend(images.numpy())

        all_confidences.extend(
            confidence.tolist()
        )


# Calculate evaluation metrics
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


# Display results
print("\n" + "=" * 50)
print("DIGITSENSE AI - FINAL TEST RESULTS")
print("=" * 50)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall: {recall * 100:.2f}%")
print(f"F1 Score: {f1 * 100:.2f}%")

correct = sum(
    a == b for a, b in zip(
        all_labels, all_predictions
    )
)

print(f"Total Images: {len(all_labels)}")
print(f"Correct Predictions: {correct}")
print(f"Incorrect Predictions: {len(all_labels) - correct}")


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
    "results/classification_report.csv"
)


# Save test metrics
metrics = {
    "Accuracy": accuracy * 100,
    "Precision": precision * 100,
    "Recall": recall * 100,
    "F1 Score": f1 * 100
}

pd.DataFrame([metrics]).to_csv(
    "results/test_metrics.csv",
    index=False
)


# Save individual predictions
predictions_df = pd.DataFrame({
    "Actual": all_labels,
    "Predicted": all_predictions,
    "Confidence": [
        c * 100 for c in all_confidences
    ]
})

predictions_df.to_csv(
    "results/predictions.csv",
    index=False
)


# Graph 1: Confusion matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=range(10)
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    linewidths=0.5
)

plt.title(
    "DigitSense AI - Confusion Matrix",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Predicted Digit")
plt.ylabel("Actual Digit")

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=200
)

plt.close()


# Graph 2: Performance metrics
plt.figure(figsize=(9, 5))

colors = [
    "#6366F1",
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
    "Model Performance Metrics",
    fontsize=16,
    fontweight="bold"
)

plt.ylabel("Percentage (%)")

plt.tight_layout()

plt.savefig(
    "results/performance_metrics.png",
    dpi=200
)

plt.close()


# Graph 3: Individual digit accuracy
digit_accuracy = (
    cm.diagonal() / cm.sum(axis=1)
) * 100

plt.figure(figsize=(10, 5))

bars = plt.bar(
    range(10),
    digit_accuracy,
    color="#6366F1"
)

plt.xticks(range(10))
plt.ylim(0, 112)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.1f}%",
        ha="center"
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
    "results/digit_accuracy.png",
    dpi=200
)

plt.close()


# Graph 4: Experiment comparison
plt.figure(figsize=(10, 5))

colors = [
    "#14B8A6" if run == best["Run"]
    else "#818CF8"
    for run in experiments["Run"]
]

bars = plt.bar(
    experiments["Run"],
    experiments["Validation Accuracy"],
    color=colors
)

plt.ylim(90, 100)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.2,
        f"{height:.2f}%",
        ha="center"
    )

plt.title(
    "Hyperparameter Experiment Comparison",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Experiment Number")
plt.ylabel("Validation Accuracy (%)")

plt.tight_layout()

plt.savefig(
    "results/experiment_comparison.png",
    dpi=200
)

plt.close()


# Graph 5: Sample predictions
plt.figure(figsize=(12, 7))

for i in range(15):

    plt.subplot(3, 5, i + 1)

    plt.imshow(
        all_images[i].reshape(8, 8),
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
    "DigitSense AI - Test Predictions",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "results/sample_predictions.png",
    dpi=200
)

plt.close()


# Log final results to the winning MLflow run
with mlflow.start_run(run_id=best["Run ID"]):

    mlflow.log_metrics({
        "test_accuracy": accuracy * 100,
        "test_precision": precision * 100,
        "test_recall": recall * 100,
        "test_f1_score": f1 * 100
    })

    files = [
        "confusion_matrix.png",
        "performance_metrics.png",
        "digit_accuracy.png",
        "experiment_comparison.png",
        "sample_predictions.png",
        "classification_report.csv",
        "test_metrics.csv",
        "predictions.csv"
    ]

    for file in files:

        mlflow.log_artifact(
            f"results/{file}",
            artifact_path="evaluation"
        )


print("\nAll evaluation graphs saved successfully!")
print("All CSV reports saved successfully!")
print("Final metrics logged in MLflow!")
print("Evaluation completed successfully!")