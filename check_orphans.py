
from pathlib import Path

ROOT = Path("datasets")

for dataset in sorted(ROOT.iterdir()):
    if not dataset.is_dir():
        continue

    print(f"\n{'=' * 50}")
    print("DATASET:", dataset.name)

    for split in ["train", "valid", "test"]:
        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"

        if not image_dir.exists() or not label_dir.exists():
            continue

        image_stems = {
            p.stem for p in image_dir.iterdir()
            if p.is_file()
        }

        label_files = list(label_dir.glob("*.txt"))

        orphans = [
            p for p in label_files
            if p.stem not in image_stems
        ]

        if not orphans:
            continue

        print(f"\n{split.upper()} - {len(orphans)} orphan labels")

        # Search for the same filename stem elsewhere
        # in the same dataset's image folders.
        all_image_stems = set()

        for folder in ["train", "valid", "test"]:
            other_dir = dataset / folder / "images"

            if other_dir.exists():
                all_image_stems.update(
                    p.stem for p in other_dir.iterdir()
                    if p.is_file()
                )

        for label in orphans:
            print("\nLabel:", label.name)

            if label.stem in all_image_stems:
                print("Image exists in another split!")
            else:
                print("Matching image not found in this dataset.")

            try:
                print("Annotation:", label.read_text(
                    encoding="utf-8"
                ).strip()[:300])
            except OSError as error:
                print("Could not read:", error)
