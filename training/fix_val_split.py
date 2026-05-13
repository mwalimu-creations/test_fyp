"""
Moves a portion of training images into val to create a proper validation split.
Ensures all 6 classes are represented in val.
Targets ~10-15% of training data for val, stratified by class.
"""
import shutil
import random
from pathlib import Path
from collections import defaultdict

TRAIN_IMG = Path("datasets/final/images/train")
TRAIN_LBL = Path("datasets/final/labels/train")
VAL_IMG   = Path("datasets/final/images/val")
VAL_LBL   = Path("datasets/final/labels/val")

VAL_TARGETS = {
    0: 150,   # motorcycle_with_rider
    1: 100,   # helmet
    2: 100,   # no_helmet
    3: 150,   # car
    4: 80,    # bus
    5: 80,    # truck
}

def get_class_to_files() -> dict[int, list[Path]]:
    """Maps each class ID to the list of label files containing it."""
    class_to_files = defaultdict(list)
    for lbl_file in TRAIN_LBL.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()
        classes_in_file = set()
        for line in lines:
            parts = line.split()
            if len(parts) == 5:
                classes_in_file.add(int(parts[0]))
        for cls_id in classes_in_file:
            class_to_files[cls_id].append(lbl_file)
    return class_to_files

def move_to_val(lbl_file: Path):
    """Moves an image+label pair from train to val."""
    for ext in [".jpg", ".png", ".jpeg"]:
        img_path = TRAIN_IMG / (lbl_file.stem + ext)
        if img_path.exists():
            shutil.move(str(img_path), VAL_IMG / img_path.name)
            break
    shutil.move(str(lbl_file), VAL_LBL / lbl_file.name)

def fix_val():
    VAL_IMG.mkdir(parents=True, exist_ok=True)
    VAL_LBL.mkdir(parents=True, exist_ok=True)

    class_to_files = get_class_to_files()
    moved: set[Path] = set()

    for cls_id, target_count in VAL_TARGETS.items():
        candidates = [f for f in class_to_files.get(cls_id, []) if f not in moved]
        random.shuffle(candidates)
        
        count = 0
        for lbl_file in candidates:
            if count >= target_count:
                break
            move_to_val(lbl_file)
            moved.add(lbl_file)
            for line in lbl_file.read_text().strip().splitlines() if lbl_file.exists() \
                        else (VAL_LBL / lbl_file.name).read_text().strip().splitlines():
                if len(line.split()) == 5 and int(line.split()[0]) == cls_id:
                    count += 1

        print(f"  Class {cls_id}: moved ~{count} instances to val")

    print(f"\nTotal files moved to val: {len(moved)}")
    print("Re-run verify_dataset.py to confirm val split looks good")

if __name__ == "__main__":
    random.seed(42)  
    fix_val()