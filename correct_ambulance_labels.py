
from pathlib import Path
import cv2
import shutil

DATASET = Path("merged_vehicle_dataset/train")

IMAGES = [
    "ede60c89b57a78bd.jpg",
    "dcc5695986bbda03.jpg"
]

CORRECT_CLASS_ID = 6  # ambulance

for filename in IMAGES:

    image_path = DATASET / "images" / filename
    label_path = DATASET / "labels" / (Path(filename).stem + ".txt")

    print("\nProcessing:", filename)

    if not image_path.exists():
        print("ERROR: Image not found:", image_path)
        continue

    if not label_path.exists():
        print("ERROR: Label not found:", label_path)
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        print("ERROR: Could not read image.")
        continue

    height, width = image.shape[:2]

    print("Image dimensions:", width, "x", height)
    print("Draw a rectangle around the COMPLETE ambulance.")
    print("Press ENTER or SPACE to confirm.")
    print("Press C to cancel.")

    # OpenCV lets you draw the bounding box manually.
    window_name = "Select ambulance - " + filename

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1200, 800)

    x, y, box_width, box_height = cv2.selectROI(
        window_name,
        image,
        fromCenter=False,
        showCrosshair=True
    )

    cv2.destroyAllWindows()

    if box_width <= 0 or box_height <= 0:
        print("Selection cancelled. Label unchanged.")
        continue

    # Convert pixel coordinates to normalized YOLO coordinates.
    x_center = (x + box_width / 2) / width
    y_center = (y + box_height / 2) / height

    normalized_width = box_width / width
    normalized_height = box_height / height

    new_line = (
        f"{CORRECT_CLASS_ID} "
        f"{x_center:.8f} "
        f"{y_center:.8f} "
        f"{normalized_width:.8f} "
        f"{normalized_height:.8f}"
    )

    # Preserve the original annotation as a backup.
    backup_path = label_path.with_suffix(".txt.bak")

    if not backup_path.exists():
        shutil.copy2(label_path, backup_path)

    # These two files currently contain one annotation each.
    label_path.write_text(new_line + "\n", encoding="utf-8")

    print("Corrected annotation:")
    print(new_line)
    print("Backup saved:", backup_path)

print("\nFinished processing ambulance annotations.")
