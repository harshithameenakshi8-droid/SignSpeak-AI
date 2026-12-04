
import csv
import os
import shutil

csv_path = os.path.join("dataset", "landmarks.csv")
backup_path = os.path.join("dataset", "landmarks_backup.csv")

if not os.path.exists(csv_path):
    print("Dataset file not found!")
    raise SystemExit

# Create backup first
shutil.copy2(csv_path, backup_path)

# Remove only A and B samples
with open(csv_path, "r", newline="") as file:
    rows = list(csv.reader(file))

header = rows[0]
remaining_rows = [
    row for row in rows[1:]
    if row and row[0] not in ["A", "B"]
]

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(header)
    writer.writerows(remaining_rows)

print("Previous A and B samples deleted!")
print("Other alphabet samples preserved.")
print("Backup saved as:", backup_path)
