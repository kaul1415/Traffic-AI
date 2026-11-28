
from pathlib import Path
from collections import Counter
import yaml

ROOT = Path("datasets")

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

for dataset in sorted(ROOT.iterdir()):

    if not dataset.is_dir():
        continue

    yaml_file = dataset / "data.yaml"

    if not yaml_file.exists():
        print(f"\n{dataset.name}: data.yaml not found")
        continue

    with open(yaml_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    names = config["names"]

    if isinstance(names, list):
        class_names = names
    else:
        class_names = [
            names[i] for i in range(len(names))
        ]

    print("\n" + "=" * 50)
    print("DATASET:", dataset.name)
    print("CLASSES:", class_names)

    for split in ["train", "valid", "test"]:

        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"

        if not image_dir.exists():
            print(f"\n{split}: images folder missing")
            continue

        if not label_dir.exists():
            print(f"\n{split}: labels folder missing")
            continue

        images = [
            p for p in image_dir.iterdir()
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        label_files = list(label_dir.glob("*.txt"))

        counts = Counter()
        unreadable = []
        invalid_ids = []
        invalid_lines = 0

        for label_file in label_files:

            try:
                lines = label_file.read_text(
                    encoding="utf-8"
                ).splitlines()

            except (OSError, UnicodeError) as error:
                unreadable.append(label_file.name)
                print("UNREADABLE:", label_file.name, error)
                continue

            for line in lines:

                parts = line.split()

                if not parts:
                    continue

                try:
                    class_id = int(float(parts[0]))

                    if class_id < 0 or class_id >= len(class_names):
                        invalid_ids.append(class_id)
                        continue

                    counts[class_id] += 1

                except (ValueError, IndexError):
                    invalid_lines += 1

        image_stems = {p.stem for p in images}
        label_stems = {p.stem for p in label_files}

        missing_labels = image_stems - label_stems
        orphan_labels = label_stems - image_stems

        print(f"\n{split.upper()}")
        print("Images:", len(images))
        print("Label files:", len(label_files))
        print("Missing label files:", len(missing_labels))
        print("Orphan label files:", len(orphan_labels))
        print("Unreadable files:", len(unreadable))
        print("Invalid class IDs:", len(invalid_ids))
        print("Invalid annotation lines:", invalid_lines)

        for class_id, name in enumerate(class_names):
            print(f"  {name}: {counts[class_id]} boxes")
