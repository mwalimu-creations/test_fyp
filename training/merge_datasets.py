import shutil
from pathlib import Path

NO_HELMET_DATASET_MAP = {
    0: 0,  
    1: 2,              
}

HELMET_DATASET_MAP = {
    0: 0,  
    1: 1,  
    2: 2,               
}

COCO_VEHICLE_MAP = {
    0: 3,   
    1: 4,   
    2: 5,   
}

DATASETS = [
    {
        "name": "no_helmet",
        "map": NO_HELMET_DATASET_MAP,
        "train_imgs": "datasets/no_helmet_dataset/train/images",
        "train_lbls": "datasets/no_helmet_dataset/train/labels",
        "val_imgs":   "datasets/no_helmet_dataset/valid/images",
        "val_lbls":   "datasets/no_helmet_dataset/valid/labels",
        "test_imgs":  "datasets/no_helmet_dataset/test/images",
        "test_lbls":  "datasets/no_helmet_dataset/test/labels",
    },
    {
        "name": "helmet",
        "map": HELMET_DATASET_MAP,
        "train_imgs": "datasets/helmet_detection/train/images",
        "train_lbls": "datasets/helmet_detection/train/labels",
        "val_imgs":   "datasets/helmet_detection/valid/images",
        "val_lbls":   "datasets/helmet_detection/valid/labels",
        "test_imgs":  "datasets/helmet_detection/test/images",
        "test_lbls":  "datasets/helmet_detection/test/labels",
    },
    {
        "name": "coco_vehicles",
        "map": COCO_VEHICLE_MAP,
        "train_imgs": "datasets/vehicles_coco_yolo26/images/train",
        "train_lbls": "datasets/vehicles_coco_yolo26/labels/train",

        # Leave these as None because you only showed train folders
        "val_imgs": None,
        "val_lbls": None,
        "test_imgs": None,
        "test_lbls": None,
    },
]

OUTPUT = Path("datasets/final")

def remap_label_file(src: Path, class_map: dict) -> list[str] | None:
    """
    Remaps class IDs in a YOLO label file.
    Returns remapped lines, or None if no valid lines remain.
    """
    lines = src.read_text().strip().splitlines()
    new_lines = []
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        src_id = int(parts[0])
        if src_id not in class_map:
            continue 
        new_id = class_map[src_id]
        new_lines.append(f"{new_id} " + " ".join(parts[1:]))
    return new_lines if new_lines else None


def copy_dataset(dataset: dict, split: str):
    name = dataset["name"]
    class_map = dataset["map"]

    img_path_value = dataset.get(f"{split}_imgs")
    lbl_path_value = dataset.get(f"{split}_lbls")

    if img_path_value is None or lbl_path_value is None:
        print(f"  {name} [{split}]: skipped, split not configured")
        return 0

    img_dir = Path(img_path_value)
    lbl_dir = Path(lbl_path_value)

    if not img_dir.exists() or not lbl_dir.exists():
        print(f"  {name} [{split}]: skipped, folder missing")
        return 0

    out_img = OUTPUT / "images" / split
    out_lbl = OUTPUT / "labels" / split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    copied = skipped = 0

    image_paths = (
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png")) +
        list(img_dir.glob("*.JPG")) +
        list(img_dir.glob("*.JPEG")) +
        list(img_dir.glob("*.PNG"))
    )

    for img_path in image_paths:
        lbl_path = lbl_dir / (img_path.stem + ".txt")

        if not lbl_path.exists():
            skipped += 1
            continue

        new_lines = remap_label_file(lbl_path, class_map)

        if new_lines is None:
            skipped += 1
            continue

        dest_name = f"{name}_{img_path.name}"
        dest_stem = f"{name}_{img_path.stem}"

        shutil.copy(img_path, out_img / dest_name)
        (out_lbl / f"{dest_stem}.txt").write_text("\n".join(new_lines) + "\n")

        copied += 1

    print(f"  {name} [{split}]: {copied} copied, {skipped} skipped")
    return copied


def verify_class_distribution(split: str):
    """Prints class instance counts after merging."""
    lbl_dir = OUTPUT / "labels" / split
    counts = {}
    for lbl_file in lbl_dir.glob("*.txt"):
        for line in lbl_file.read_text().strip().splitlines():
            if line.strip():
                cls_id = int(line.split()[0])
                counts[cls_id] = counts.get(cls_id, 0) + 1

    class_names = {
        0: "motorcycle_with_rider",
        1: "helmet",
        2: "no_helmet",
        3: "car",
        4: "bus",
        5: "truck",
    }
    print(f"\n  Class distribution [{split}]:")
    for cls_id in sorted(counts):
        name = class_names.get(cls_id, f"class_{cls_id}")
        print(f"    {cls_id} {name}: {counts[cls_id]}")


if __name__ == "__main__":
    print("Merging datasets...\n")

    for split in ["train", "val", "test"]:
        print(f"[{split}]")
        total = 0

        for ds in DATASETS:
            total += copy_dataset(ds, split)

        print(f"  Total: {total} images\n")
        verify_class_distribution(split)

    print("\nDone. Update training/dataset.yaml path and run training.")