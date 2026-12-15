import pandas as pd
import os
import hashlib
from collections import defaultdict

MANIFEST = "ML/dataset/processed/clean_manifest.csv"

df = pd.read_csv(MANIFEST)

counts = df["label"].value_counts()

minority_labels = counts[counts <= 100].index

df = df[df["label"].isin(minority_labels)]

hash_groups = defaultdict(list)

print("Checking minority class images...")

for index, row in enumerate(df.itertuples()):

    path = row.image_path

    if not os.path.isfile(path):
        continue

    try:
        with open(path, "rb") as image:

            digest = hashlib.sha256(image.read()).hexdigest()

        hash_groups[digest].append({"path": path, "label": row.label})

    except Exception as error:

        print("Error:", path, error)


duplicates = {
    digest: records for digest, records in hash_groups.items() if len(records) > 1
}

print("\nTOTAL MINORITY IMAGES:", len(df))

print("UNIQUE FILE HASHES:", len(hash_groups))

print("DUPLICATE GROUPS:", len(duplicates))

print("\nDUPLICATE DETAILS:\n")

for digest, records in duplicates.items():

    print("\nHash:", digest[:16])

    for record in records:

        print(record["label"], "->", record["path"])

print("\nInspection complete.")
