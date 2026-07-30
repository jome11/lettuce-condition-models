import os
import json
from PIL import Image

# Point this at wherever you extracted v3
BASE_DIR = "datasets/lettuce detections.v3i.coco"
SPLITS = ["train", "valid", "test"]
OUTPUT_DIR = "disease_dataset_cropped"

os.makedirs(OUTPUT_DIR, exist_ok=True)

total_crops = 0

for split in SPLITS:
    split_dir = os.path.join(BASE_DIR, split)
    annotation_path = os.path.join(split_dir, "_annotations.coco.json")

    print(f"Processing {split}...")
    with open(annotation_path, "r") as f:
        coco = json.load(f)

    # Build lookup tables: image_id -> filename, category_id -> class name
    images_by_id = {img["id"]: img["file_name"] for img in coco["images"]}
    categories_by_id = {cat["id"]: cat["name"] for cat in coco["categories"]}

    for ann in coco["annotations"]:
        image_id = ann["image_id"]
        category_id = ann["category_id"]
        bbox = ann["bbox"]              # COCO format: [x_min, y_min, width, height]

        filename = images_by_id.get(image_id)
        class_name = categories_by_id.get(category_id)

        if filename is None or class_name is None:
            continue

        image_path = os.path.join(split_dir, filename)
        if not os.path.exists(image_path):
            continue

        # Create output folder for this class if it doesn't exist
        class_folder = os.path.join(OUTPUT_DIR, class_name)
        os.makedirs(class_folder, exist_ok=True)

        # Crop the box out of the full image
        x, y, w, h = bbox
        img = Image.open(image_path).convert("RGB")
        cropped = img.crop((x, y, x + w, y + h))

        # Save with a unique name so crops from different images don't overwrite each other
        crop_filename = f"{split}_{image_id}_{ann['id']}.jpg"
        cropped.save(os.path.join(class_folder, crop_filename))
        total_crops += 1

print(f"Done. Total cropped images saved: {total_crops}")
print(f"Output folders created in: {OUTPUT_DIR}")