
import csv
import os
from collections import Counter

path = "dataset/landmarks.csv"

if not os.path.exists(path):
    print("Dataset not found!")
    raise SystemExit

with open(path, "r", newline="") as file:
    reader = csv.reader(file)
    header = next(reader)
    rows = list(reader)

counts = Counter(row[0] for row in rows if row)

print("\n===== SIGNSPEAK AI DATASET REPORT =====")
print("Total samples:", len(rows))
print("Features per sample:", len(header) - 1)

print("\nAlphabet sample counts:")
for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    print(f"{letter}: {counts.get(letter, 0)}")

print("\nMissing letters:", [
    letter for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if counts.get(letter, 0) == 0
])

print("\nDataset verification completed!")
