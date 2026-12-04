
import csv
import os
import pickle
import random
import numpy as np
from collections import defaultdict, Counter

DATASET = "dataset/landmarks.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "hand_sign_model.pkl")

# Load dataset
X = []
y = []

with open(DATASET, "r", newline="") as file:
    reader = csv.reader(file)
    header = next(reader)

    for row in reader:
        if not row or row[0] == "Z":
            continue

        y.append(row[0])
        X.append([float(value) for value in row[1:]])

X = np.array(X, dtype=np.float32)
y = np.array(y)

if X.shape[1] != 63:
    raise ValueError("Expected 63 features per sample.")

print("Dataset loaded:", X.shape)
print("Classes:", sorted(set(y)))

# Create a test split for each letter
random.seed(42)
groups = defaultdict(list)

for index, label in enumerate(y):
    groups[label].append(index)

train_indices = []
test_indices = []

for label, indices in groups.items():
    random.shuffle(indices)
    split = max(1, int(len(indices) * 0.2))
    test_indices.extend(indices[:split])
    train_indices.extend(indices[split:])

X_train = X[train_indices]
y_train = y[train_indices]
X_test = X[test_indices]
y_test = y[test_indices]

# KNN prediction
def predict(samples, training_data, training_labels, k=3):
    predictions = []

    for sample in samples:
        distances = np.linalg.norm(
            training_data - sample,
            axis=1
        )

        nearest = np.argsort(distances)[:k]
        votes = Counter(training_labels[nearest])
        predictions.append(votes.most_common(1)[0][0])

    return np.array(predictions)

# Evaluate model
predictions = predict(X_test, X_train, y_train)
accuracy = np.mean(predictions == y_test) * 100

print("\n===== MODEL EVALUATION =====")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print(f"Test accuracy: {accuracy:.2f}%")

# Save all A-Y samples for final prediction
os.makedirs(MODEL_DIR, exist_ok=True)

model = {
    "X": X,
    "y": y,
    "k": 3,
    "labels": sorted(set(y))
}

with open(MODEL_PATH, "wb") as file:
    pickle.dump(model, file)

print("\nMODEL TRAINED SUCCESSFULLY!")
print("Saved at:", MODEL_PATH)
