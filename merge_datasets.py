from pathlib import Path
from collections import Counter, defaultdict
import shutil
import hashlib
import argparse
import math
import yaml

# =========================================================
# 1. FINAL MODEL CLASSES
# =========================================================

CLASSES = [
    "two_wheeler",
    "auto",
    "car",
    "lcv",
    "bus",
    "truck",
    "ambulance"
]

CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

SPLITS = {
    "train": "train",
    "valid": "val",
    "val": "val",
    "test": "test"
}

# =========================================================
# 2. SOURCE CLASS MAPPING
# =========================================================

NAME_MAP = {
    "bike": "two_wheeler",

    "auto": "auto",
    "autorickshaw": "auto",
    "autorikshaw": "auto",
    "toto": "auto",

    "car": "car",

    "lcv": "lcv",
    "pickup": "lcv",
    "van": "lcv",

    "bus": "bus",

    "hcv": "truck",
    "truck": "truck",

    "ambulance": "ambulance",
    "ambulanceoff": "ambulance",
    "ambulanceon": "ambulance",
}

# Tempo, bicycle, tractor, human_powered and police vehicle
# are deliberately excluded for now.


# =========================================================
# 3. HELPER FUNCTIONS
# =========================================================

def normalize_name(name):
    return "".join(
        char.lower()
        for char in str(name)
        if char.isalnum()
    )


def load_classes(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)

    names = data["names"]

    if isinstance(names, dict):
        names = [
            names[k]
            for k in sorted(names, key=lambda x: int(x))
        ]

    return list(names)


def get_hash(file_path):
    sha = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha.update(chunk)

    return sha.hexdigest()


def find_images(src_root):
    """
    Collect all supported images and their target splits.
    """

    records = []

    datasets = sorted(
        folder
        for folder in src_root.iterdir()
        if folder.is_dir()
    )

    for dataset in datasets:

        for source_split, target_split in SPLITS.items():

            image_dir = dataset / source_split / "images"

            if not image_dir.exists():
                continue

            for image_file in sorted(image_dir.iterdir()):

                if image_file.is_file() and (
                    image_file.suffix.lower() in IMAGE_EXTENSIONS
                ):
                    records.append({
                        "dataset": dataset,
                        "dataset_name": dataset.name,
                        "source_split": source_split,
                        "target_split": target_split,
                        "image": image_file,
                        "label": (
                            dataset
                            / source_split
                            / "labels"
                            / (image_file.stem + ".txt")
                        )
                    })

    return records


# =========================================================
# 4. DUPLICATE IMAGE CHECK
# =========================================================

def check_duplicates(records, report):

    hash_records = defaultdict(list)

    print("\nChecking image hashes across all datasets...")

    for record in records:

        try:
            image_hash = get_hash(record["image"])

        except OSError as error:
            report["image_read_errors"] += 1

            print(
                f"[IMAGE READ ERROR] {record['image']}: {error}"
            )
            continue

        record["hash"] = image_hash
        hash_records[image_hash].append(record)

    cross_split_hashes = set()
    same_split_duplicates = set()

    for image_hash, copies in hash_records.items():

        splits = {
            item["target_split"]
            for item in copies
        }

        if len(splits) > 1:

            cross_split_hashes.add(image_hash)

            report["cross_split_duplicates"] += len(copies)

            names = [
                f"{item['dataset_name']}/{item['image'].name}"
                for item in copies
            ]

            report["duplicate_details"].append(
                ("CROSS-SPLIT", names)
            )

        elif len(copies) > 1:

            same_split_duplicates.add(image_hash)

            # Keep the first copy in deterministic order.
            copies.sort(
                key=lambda item: (
                    item["dataset_name"],
                    str(item["image"])
                )
            )

            report["same_split_duplicates"] += len(copies) - 1

            names = [
                f"{item['dataset_name']}/{item['image'].name}"
                for item in copies
            ]

            report["duplicate_details"].append(
                ("SAME-SPLIT", names)
            )

    # Exclude every image whose hash occurs in multiple splits.
    # For same-split duplicates, keep only the first copy.
    seen_same_split = set()
    valid_records = []

    for record in records:

        if "hash" not in record:
            continue

        image_hash = record["hash"]

        if image_hash in cross_split_hashes:
            continue

        if image_hash in seen_same_split:
            continue

        seen_same_split.add(image_hash)
        valid_records.append(record)

    print(
        "Images excluded due to cross-split duplication:",
        report["cross_split_duplicates"]
    )

    print(
        "Repeated copies removed within the same split:",
        report["same_split_duplicates"]
    )

    return valid_records


# =========================================================
# 5. LABEL VALIDATION AND REMAPPING
# =========================================================


def process_labels(label_file, source_classes, report, dataset_name="unknown", image_name="unknown"):

    if not label_file.exists():
        report["missing_labels"] += 1
        return "missing", []

    try:
        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

    except (OSError, UnicodeError) as error:
        report["label_read_errors"] += 1
        print(f"[LABEL READ ERROR] {label_file}: {error}")
        return "missing", []

    nonempty_lines = [
        line for line in lines if line.strip()
    ]

    if not nonempty_lines:
        return "negative", []

    output_lines = []

    def invalid_box(reason, line_number, original_line, values):
        report["invalid_boxes"] += 1
        print("\n[INVALID BOUNDING BOX]")
        print(f"Dataset: {dataset_name}")
        print(f"Image: {image_name}")
        print(f"Label: {label_file}")
        print(f"Line number: {line_number}")
        print(f"Reason: {reason}")
        print(f"Original annotation: {original_line}")
        print(f"Coordinates: {values}")

    for line_number, line in enumerate(nonempty_lines, start=1):

        parts = line.split()

        try:
            old_id = int(parts[0])
            values = list(map(float, parts[1:]))

        except (ValueError, IndexError):
            report["invalid_lines"] += 1
            continue

        if old_id < 0 or old_id >= len(source_classes):
            report["invalid_ids"] += 1
            continue

        if not all(math.isfinite(v) for v in values):
            invalid_box(
                "NaN or infinite coordinate",
                line_number, line, values
            )
            continue

        if len(values) == 4:
            x, y, w, h = values

        elif len(values) >= 6 and len(values) % 2 == 0:
            xs = values[0::2]
            ys = values[1::2]

            x_min = min(xs)
            x_max = max(xs)
            y_min = min(ys)
            y_max = max(ys)

            x = (x_min + x_max) / 2
            y = (y_min + y_max) / 2
            w = x_max - x_min
            h = y_max - y_min

        else:
            report["invalid_lines"] += 1
            continue

        if not all(0 <= v <= 1 for v in values):
            invalid_box(
                "Original coordinates outside [0, 1]",
                line_number, line, values
            )
            continue

        if w <= 0 or h <= 0:
            invalid_box(
                f"Non-positive width or height: w={w}, h={h}",
                line_number, line, values
            )
            continue

        # Clip bounding boxes to image boundaries.
        x1 = max(0.0, x - w / 2)
        y1 = max(0.0, y - h / 2)

        x2 = min(1.0, x + w / 2)
        y2 = min(1.0, y + h / 2)

        # Reconstruct clipped bounding box.
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2

        w = x2 - x1
        h = y2 - y1

        # Ensure the clipped box is still valid.
        if w <= 0 or h <= 0:

            invalid_box(
                "Bounding box became invalid after clipping",
                line_number, line, values
            )
            continue

        original_name = source_classes[old_id]
        normalized_name = normalize_name(original_name)
        target_name = NAME_MAP.get(normalized_name)

        if target_name is None:
            report["dropped_classes"][original_name] += 1
            continue

        new_id = CLASS_ID[target_name]

        output_lines.append(
            f"{new_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
        )

        report["mapped_boxes"][target_name] += 1

        if len(values) > 4:
            report["polygons_converted"] += 1

    if not output_lines:
        report["images_only_excluded"] += 1
        return "excluded_only", []

    return "keep", output_lines


# =========================================================
# 6. MAIN MERGE FUNCTION
# =========================================================

def merge_datasets(src_root, out_root, dry_run=False):

    src_root = Path(src_root).resolve()
    out_root = Path(out_root).resolve()

    if not src_root.exists():
        print(f"Source folder does not exist: {src_root}")
        return

    if src_root == out_root or src_root in out_root.parents:
        print(
            "ERROR: Output folder must not be inside the source "
            "dataset folder."
        )
        return

    if out_root.exists() and any(out_root.iterdir()) and not dry_run:

        print(
            "\nERROR: Output folder already exists and is not empty:"
        )
        print(out_root)
        print(
            "\nRename or remove the old output folder before "
            "running the actual merge."
        )
        return

    report = {
        "images": Counter(),
        "mapped_boxes": Counter(),
        "dropped_classes": Counter(),

        "missing_labels": 0,
        "label_read_errors": 0,
        "image_read_errors": 0,

        "invalid_lines": 0,
        "invalid_ids": 0,
        "invalid_boxes": 0,

        "polygons_converted": 0,
        "images_only_excluded": 0,
        "negative_images": 0,

        "cross_split_duplicates": 0,
        "same_split_duplicates": 0,
        "duplicate_details": []
    }

    # Collect images from all datasets.
    records = find_images(src_root)

    if not records:
        print("No supported images found.")
        return

    print("\nTotal source images found:", len(records))

    # Load and display source classes.
    datasets = sorted(
        folder
        for folder in src_root.iterdir()
        if folder.is_dir()
    )

    dataset_classes = {}

    for dataset in datasets:

        yaml_path = dataset / "data.yaml"

        if not yaml_path.exists():
            print(f"[SKIP] {dataset.name}: data.yaml missing")
            continue

        source_classes = load_classes(yaml_path)
        dataset_classes[dataset.name] = source_classes

        print(f"\nDataset: {dataset.name}")
        print("Original classes:", source_classes)

        for original_id, original_class in enumerate(source_classes):

            target = NAME_MAP.get(
                normalize_name(original_class)
            )

            if target:
                print(
                    f"  {original_id}: {original_class} -> {target}"
                )
            else:
                print(
                    f"  {original_id}: {original_class} -> EXCLUDED"
                )

    # Remove records from datasets without a valid data.yaml.
    records = [
        record for record in records
        if record["dataset_name"] in dataset_classes
    ]

    # Detect duplicates before processing labels.
    records = check_duplicates(records, report)

    # Process images and labels.
    copied_images = 0

    for record in records:

        dataset_name = record["dataset_name"]
        image_file = record["image"]
        label_file = record["label"]
        target_split = record["target_split"]

        source_classes = dataset_classes[dataset_name]

        status, lines = process_labels(
            label_file,
            source_classes,
            report,
            dataset_name=dataset_name,
            image_name=image_file.name
        )

        if status == "missing":

            print(
                f"[SKIP] Missing/unreadable label: "
                f"{dataset_name}/{image_file.name}"
            )
            continue

        if status == "excluded_only":
            continue

        if status == "negative":
            report["negative_images"] += 1

        destination_image = (
            out_root / target_split / "images"
        )

        destination_label = (
            out_root / target_split / "labels"
        )

        if not dry_run:

            destination_image.mkdir(
                parents=True,
                exist_ok=True
            )

            destination_label.mkdir(
                parents=True,
                exist_ok=True
            )

            relative_source = image_file.relative_to(src_root)

            new_stem = hashlib.sha256(
                str(relative_source).encode("utf-8")
            ).hexdigest()[:16]

            destination_file = (
                destination_image /
                (new_stem + image_file.suffix.lower())
            )

            try:
                shutil.copy2(image_file, destination_file)

            except OSError as error:
                print("\n========== COPY FAILURE ==========")
                print("Dataset:", dataset_name)
                print("Source image:", image_file)
                print("Source exists:", image_file.exists())
                print("Source path length:", len(str(image_file)))
                print("Destination:", destination_file)
                print("Destination folder exists:", destination_image.exists())
                print("Destination path length:", len(str(destination_file)))
                print("Error:", repr(error))
                print("==================================\n")
                raise

            (destination_label / (new_stem + ".txt")).write_text(
                "\n".join(lines) + ("\n" if lines else ""),
                encoding="utf-8"
            )

        report["images"][target_split] += 1
        copied_images += 1

    # =====================================================
    # 7. CREATE YOLO DATA YAML
    # =====================================================

    if not dry_run:

        config = {
            "path": str(out_root),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {
                i: name
                for i, name in enumerate(CLASSES)
            }
        }

        out_root.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            out_root / "data.yaml",
            "w",
            encoding="utf-8"
        ) as file:

            yaml.safe_dump(
                config,
                file,
                sort_keys=False
            )

    # =====================================================
    # 8. FINAL REPORT
    # =====================================================

    print("\n" + "=" * 60)
    print("MERGE SUMMARY")
    print("=" * 60)

    print("Images retained:", copied_images)

    print("\nImages per split:")

    for split in ("train", "val", "test"):

        print(
            f"{split:5s}: {report['images'][split]}"
        )

    print("\nMapped bounding boxes:")

    for class_name in CLASSES:

        print(
            f"{class_name:15s}: "
            f"{report['mapped_boxes'][class_name]}"
        )

    print("\nExcluded class annotations:")

    for name, count in sorted(
        report["dropped_classes"].items()
    ):

        print(f"{name:20s}: {count}")

    print("\nData quality:")

    print("Missing labels:", report["missing_labels"])
    print("Label read errors:", report["label_read_errors"])
    print("Image read errors:", report["image_read_errors"])
    print("Invalid lines:", report["invalid_lines"])
    print("Invalid class IDs:", report["invalid_ids"])
    print("Invalid bounding boxes:", report["invalid_boxes"])

    print(
        "Polygons converted:",
        report["polygons_converted"]
    )

    print(
        "Genuine background images retained:",
        report["negative_images"]
    )

    print(
        "Images containing only excluded classes skipped:",
        report["images_only_excluded"]
    )

    print("\nDuplicate image checks:")

    print(
        "Copies excluded due to cross-split duplicates:",
        report["cross_split_duplicates"]
    )

    print(
        "Repeated copies removed within the same split:",
        report["same_split_duplicates"]
    )

    if report["duplicate_details"]:

        print("\nDuplicate examples:")

        for duplicate_type, names in report["duplicate_details"][:10]:

            print(f"\n{duplicate_type}:")

            for name in names:
                print(" ", name)

    if dry_run:

        print(
            "\nDRY RUN: No images copied and no data.yaml created."
        )

    else:

        print("\nMerged dataset location:")
        print(out_root)


# =========================================================
# 9. PROGRAM ENTRY
# =========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Merge and remap Indian vehicle datasets."
    )

    parser.add_argument(
        "source",
        help="Folder containing original datasets"
    )

    parser.add_argument(
        "output",
        help="Output folder for merged dataset"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Analyze without copying files"
    )

    args = parser.parse_args()

    merge_datasets(
        args.source,
        args.output,
        dry_run=args.dry_run
    )