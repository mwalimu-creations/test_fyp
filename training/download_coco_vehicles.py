# training/download_coco_vehicles.py

import fiftyone as fo
import fiftyone.zoo as foz
from pathlib import Path

EXPORT_DIR = "datasets/vehicles_coco_yolo26"
CLASSES = ["car", "bus", "truck"]
MAX_SAMPLES = 2000


dataset = foz.load_zoo_dataset(
    "coco-2017",
    split="train",
    label_types=["detections"],
    classes=CLASSES,
    max_samples=MAX_SAMPLES,
    dataset_name="coco_vehicles_train",
    shuffle=True,
)

print(f"Downloaded {len(dataset)} samples")


dataset.export(
    export_dir=EXPORT_DIR,
    
    # YOLO export format
    dataset_type=fo.types.YOLOv5Dataset,

    # COCO detection field
    label_field="ground_truth",

    # only keep these classes
    classes=CLASSES,

    # optional but useful
    split="train",
)

print(f"Exported dataset to: {EXPORT_DIR}")

yaml_path = Path(EXPORT_DIR) / "data.yaml"

yaml_text = f"""
path: {Path(EXPORT_DIR).resolve()}

train: images/train
val: images/train

names:
  0: car
  1: bus
  2: truck
"""

yaml_path.write_text(yaml_text.strip())

print(f"Created YOLO config: {yaml_path}")