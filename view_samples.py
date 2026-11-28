
from pathlib import Path
import random
import cv2
import matplotlib.pyplot as plt

DATASETS = {
    "indian_vehicle_1": [
        "ambulance", "auto", "bike", "bus", "car",
        "pickup", "tempo", "truck", "van"
    ],
    "indian_vehicle_3": [
        "Auto-Rickshaw", "Bike", "Bus", "Car",
        "HCV", "LCV", "Toto"
    ]
}

for dataset, classes in DATASETS.items():
    image_dir = Path("datasets") / dataset / "train" / "images"
    label_dir = Path("datasets") / dataset / "train" / "labels"

    print(f"\nDATASET: {dataset}")

    for class_id, class_name in enumerate(classes):
        matching_labels = []

        for label_file in label_dir.glob("*.txt"):
            try:
                lines = label_file.read_text().splitlines()

                if any(
                    line.strip() and int(line.split()[0]) == class_id
                    for line in lines
                ):
                    matching_labels.append(label_file)

            except (OSError, ValueError, IndexError):
                continue

        if not matching_labels:
            print(f"{class_name}: No samples found")
            continue

        label_file = random.choice(matching_labels)
        image_file = image_dir / (label_file.stem + ".jpg")

        if not image_file.exists():
            print(f"{class_name}: Matching JPG not found")
            continue

        image = cv2.imread(str(image_file))

        if image is None:
            print(f"{class_name}: Could not open image")
            continue

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        plt.figure(figsize=(7, 5))
        plt.imshow(image)
        plt.title(f"{dataset} - {class_name}")
        plt.axis("off")
        plt.show()
