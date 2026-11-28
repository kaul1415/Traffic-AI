
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

# ==========================================
# 1. DATASET CONFIGURATION
# ==========================================

DATASET = Path("merged_vehicle_dataset")

SPLIT = "train"

CLASS_NAMES = [
    "two_wheeler",
    "auto",
    "car",
    "lcv",
    "bus",
    "truck",
    "ambulance"
]

# Number of images to display for each class
SAMPLES_PER_CLASS = 3

# ==========================================
# 2. FIND IMAGE AND LABEL FOLDERS
# ==========================================

image_dir = DATASET / SPLIT / "images"
label_dir = DATASET / SPLIT / "labels"

if not image_dir.exists() or not label_dir.exists():
    raise FileNotFoundError(
        "Could not find merged dataset image/label folders."
    )

image_extensions = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Map image filenames to their paths
image_files = {
    image.stem: image
    for image in image_dir.iterdir()
    if image.is_file()
    and image.suffix.lower() in image_extensions
}

# ==========================================
# 3. FIND IMAGES FOR EACH CLASS
# ==========================================

for class_id, class_name in enumerate(CLASS_NAMES):

    matching_labels = []

    for label_file in label_dir.glob("*.txt"):

        try:
            lines = label_file.read_text(
                encoding="utf-8"
            ).splitlines()

            contains_class = False

            for line in lines:

                values = line.split()

                if not values:
                    continue

                if int(values[0]) == class_id:
                    contains_class = True
                    break

            if contains_class:
                matching_labels.append(label_file)

        except (OSError, ValueError, IndexError):
            continue

    print(
        f"\n{class_name}: "
        f"{len(matching_labels)} matching images"
    )

    if not matching_labels:
        print("No images found.")
        continue

    samples = random.sample(
        matching_labels,
        min(SAMPLES_PER_CLASS, len(matching_labels))
    )

    # ======================================
    # 4. DISPLAY SELECTED IMAGES
    # ======================================

    for label_file in samples:

        image_file = image_files.get(label_file.stem)

        if image_file is None:
            print("Matching image not found:", label_file.stem)
            continue

        image = cv2.imread(str(image_file))
        print("\nDisplaying image:", image_file.name)
        print("Label file:", label_file.name)

        if image is None:
            print("Could not read:", image_file)
            continue

        height, width = image.shape[:2]

        # Draw all annotations in this image
        lines = label_file.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:

            values = line.split()

            if len(values) < 5:
                continue

            box_class = int(values[0])

            x_center, y_center, box_width, box_height = (
                map(float, values[1:5])
            )

            # Convert normalized YOLO coordinates
            # into pixel coordinates
            x1 = int((x_center - box_width / 2) * width)
            y1 = int((y_center - box_height / 2) * height)

            x2 = int((x_center + box_width / 2) * width)
            y2 = int((y_center + box_height / 2) * height)

            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))

            if box_class >= len(CLASS_NAMES):
                continue

            box_name = CLASS_NAMES[box_class]

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                image,
                box_name,
                (x1, max(y1 - 8, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

        plt.figure(figsize=(10, 7))
        plt.imshow(image)

        plt.title(
            f"{class_name} | {image_file.name}"
        )

        plt.axis("off")
        plt.tight_layout()
        plt.show()
