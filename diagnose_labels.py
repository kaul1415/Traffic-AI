
from pathlib import Path
from collections import Counter, defaultdict

DATASETS = [
    "ambulance",
    "indian_vehicle_1",
    "indian_vehicle_2",
    "indian_vehicle_3"
]

SPLITS = ["train", "valid", "test"]

ROOT = Path("datasets")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

issues = defaultdict(Counter)
examples = defaultdict(list)


for dataset_name in DATASETS:

    dataset_path = ROOT / dataset_name

    print("\n" + "=" * 70)
    print("DATASET:", dataset_name)
    print("=" * 70)

    for split in SPLITS:

        image_dir = dataset_path / split / "images"
        label_dir = dataset_path / split / "labels"

        if not image_dir.exists():
            continue

        images = [
            p for p in image_dir.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in labels}

        missing_labels = image_stems - label_stems
        orphan_labels = label_stems - image_stems

        print(f"\nSplit: {split}")
        print("Images:", len(images))
        print("Label files:", len(labels))
        print("Missing label files:", len(missing_labels))
        print("Orphan label files:", len(orphan_labels))

        for stem in missing_labels:
            issues[(dataset_name, split)]["missing_labels"] += 1

            if len(examples[(dataset_name, split, "missing_labels")]) < 5:
                examples[(dataset_name, split, "missing_labels")].append(stem)

        for stem in orphan_labels:
            issues[(dataset_name, split)]["orphan_labels"] += 1

            if len(examples[(dataset_name, split, "orphan_labels")]) < 5:
                examples[(dataset_name, split, "orphan_labels")].append(stem)

        # Inspect actual annotation lines
        if not label_dir.exists():
            continue

        for label_file in labels:

            try:
                lines = label_file.read_text(
                    encoding="utf-8"
                ).splitlines()

            except Exception as error:
                issues[(dataset_name, split)]["read_errors"] += 1
                print(
                    f"[READ ERROR] {label_file}: "
                    f"{type(error).__name__}: {error}"
                )
                continue

            for line_number, line in enumerate(lines, start=1):

                if not line.strip():
                    continue

                parts = line.split()

                if len(parts) != 5:

                    issues[(dataset_name, split)]["wrong_column_count"] += 1

                    key = (
                        dataset_name,
                        split,
                        "wrong_column_count"
                    )

                    if len(examples[key]) < 10:
                        examples[key].append(
                            f"{label_file.name}, line {line_number}: {line}"
                        )

                    continue

                try:
                    values = [float(x) for x in parts]

                except ValueError:

                    issues[(dataset_name, split)]["non_numeric"] += 1

                    key = (dataset_name, split, "non_numeric")

                    if len(examples[key]) < 10:
                        examples[key].append(
                            f"{label_file.name}, line {line_number}: {line}"
                        )

                    continue

                class_id = values[0]

                if not class_id.is_integer():

                    issues[(dataset_name, split)]["non_integer_class_id"] += 1

                    key = (
                        dataset_name,
                        split,
                        "non_integer_class_id"
                    )

                    if len(examples[key]) < 10:
                        examples[key].append(
                            f"{label_file.name}, line {line_number}: {line}"
                        )

                    continue

                coordinates = values[1:]

                if not all(0 <= value <= 1 for value in coordinates):

                    issues[(dataset_name, split)]["coordinate_range"] += 1

                    key = (
                        dataset_name,
                        split,
                        "coordinate_range"
                    )

                    if len(examples[key]) < 10:
                        examples[key].append(
                            f"{label_file.name}, line {line_number}: {line }"
                        )

                    continue

                if coordinates[2] <= 0 or coordinates[3] <= 0:

                    issues[(dataset_name, split)]["zero_size_box"] += 1

                    key = (
                        dataset_name,
                        split,
                        "zero_size_box"
                    )

                    if len(examples[key]) < 10:
                        examples[key].append(
                            f"{label_file.name}, line {line_number}: {line}"
                        )


print("\n\n" + "=" * 70)
print("DIAGNOSTIC SUMMARY")
print("=" * 70)

for key, counter in issues.items():

    dataset, split = key

    print(f"\n{dataset} / {split}")

    for issue_name, count in counter.items():
        print(f"  {issue_name}: {count}")


print("\n\n" + "=" * 70)
print("SAMPLE PROBLEMATIC LINES")
print("=" * 70)

for key, sample_list in examples.items():

    if not sample_list:
        continue

    print(f"\n{key}")

    for sample in sample_list:
        print(" ", sample)
