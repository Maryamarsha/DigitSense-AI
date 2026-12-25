from sklearn.datasets import load_digits
import matplotlib.pyplot as plt

# Load dataset
digits = load_digits()

# Display dataset information
print("Dataset Information")
print("Total images:", len(digits.images))
print("Data shape:", digits.data.shape)
print("Image shape:", digits.images.shape)
print("Target shape:", digits.target.shape)
print("Classes:", digits.target_names)

# Display first image as numbers
print("\nFirst image pixel values:")
print(digits.images[0])

print("\nActual label:", digits.target[0])

# Display first 10 handwritten digits
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(digits.images[i], cmap="gray")
    plt.title(f"Label: {digits.target[i]}")
    plt.axis("off")

plt.suptitle("DigitSense AI - Dataset Samples")
plt.tight_layout()
plt.savefig("dataset_samples.png")
plt.show()