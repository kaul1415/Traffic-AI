
from pathlib import Path
import hashlib

SOURCE = Path("datasets").resolve()

TARGETS = {
    "ede60c89b57a78bd",
    "dcc5695986bbda03"
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for dataset in SOURCE.iterdir():

    if not dataset.is_dir():
        continue

    for split in ["train", "valid", "val", "test"]:

        image_dir = dataset / split / "images"
        label_dir = dataset / split / "labels"

        if not image_dir.exists():
            continue

        for image in image_dir.iterdir():

            if image.suffix.lower() not in EXTENSIONS:
                continue

            relative_path = image.relative_to(SOURCE)

            generated_name = hashlib.sha256(
                str(relative_path).encode("utf-8")
            ).hexdigest()[:16]

            if generated_name in TARGETS:

                label = label_dir / (image.stem + ".txt")

                print("\n" + "=" * 60)
                print("MATCH FOUND")
                print("Generated filename:", generated_name)
                print("Original dataset:", dataset.name)
                print("Original split:", split)
                print("Original image:", image)
                print("Original label:", label)

                if label.exists():
                    print("\nOriginal annotation:")
                    print(label.read_text(encoding="utf-8"))
                else:
                    print("\nOriginal label not found.")

                print("\nOriginal data.yaml:")
                yaml_file = dataset / "data.yaml"

                if yaml_file.exists():
                    print(yaml_file.read_text(encoding="utf-8"))
