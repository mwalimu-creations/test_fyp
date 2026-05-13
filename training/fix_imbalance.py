# training/fix_imbalance.py
"""
Fixes helmet/no_helmet imbalance by removing helmet-only images
until the ratio reaches the target.

Strategy: remove images that contain ONLY helmet (and motorcycle_with_rider)
but NO no_helmet. These are the least informative images for violation detection
since the violation detector needs to distinguish helmet vs no_helmet.
"""
import random
import shutil
from pathlib import Path
from collections import defaultdict

TRAIN_IMG = Path("datasets/final/images/train")
TRAIN_LBL = Path("datasets/final/labels/train")
BACKUP_IMG = Path("datasets/final/images/train_helmet_backup")
BACKUP_LBL = Path("datasets/final/labels/train_helmet_backup")

TARGET_RATIO = 1.5   # helmet:no_helmet target
RANDOM_SEED  = 42

def get_class_counts(lbl_dir: Path) -> dict:
    counts = defaultdict(int)
    for lbl_file in lbl_dir.glob("*.txt"):
        for line in lbl_file.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) == 5:
                counts[int(parts[0])] += 1
    return counts

def get_helmet_only_files(lbl_dir: Path) -> list[Path]:
    """
    Returns label files that contain helmet (class 1) but NOT no_helmet (class 2).
    These are safe to remove for balancing since they don't contribute
    to teaching the model the no_helmet class.
    """
    helmet_only = []
    for lbl_file in lbl_dir.glob("*.txt"):
        classes = set()
        for line in lbl_file.read_text().strip().splitlines():
            parts = line.split()
            if len(parts) == 5:
                classes.add(int(parts[0]))
        if 1 in classes and 2 not in classes:
            helmet_only.append(lbl_file)
    return helmet_only

def count_helmet_instances(lbl_file: Path) -> int:
    count = 0
    for line in lbl_file.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) == 5 and int(parts[0]) == 1:
            count += 1
    return count

def fix_imbalance(dry_run: bool = True):
    # Current state
    counts = get_class_counts(TRAIN_LBL)
    helmet_count    = counts.get(1, 0)
    no_helmet_count = counts.get(2, 0)
    current_ratio   = helmet_count / max(no_helmet_count, 1)

    print(f"Current state:")
    print(f"  helmet:    {helmet_count}")
    print(f"  no_helmet: {no_helmet_count}")
    print(f"  ratio:     {current_ratio:.1f}:1")
    print(f"  target:    {TARGET_RATIO}:1")

    # How many helmet instances need to be removed
    target_helmet = int(no_helmet_count * TARGET_RATIO)
    to_remove_instances = helmet_count - target_helmet

    if to_remove_instances <= 0:
        print("\nAlready within target ratio. Nothing to do.")
        return

    print(f"\nNeed to remove ~{to_remove_instances} helmet instances")

    # Get candidate files (helmet-only — safest to remove)
    candidates = get_helmet_only_files(TRAIN_LBL)
    random.seed(RANDOM_SEED)
    random.shuffle(candidates)

    print(f"Helmet-only files available to remove: {len(candidates)}")

    # Select files to remove until we've shed enough instances
    files_to_remove = []
    removed_instances = 0
    for lbl_file in candidates:
        if removed_instances >= to_remove_instances:
            break
        files_to_remove.append(lbl_file)
        removed_instances += count_helmet_instances(lbl_file)

    print(f"Files to remove: {len(files_to_remove)}")
    print(f"Helmet instances that will be removed: {removed_instances}")
    print(f"Projected helmet count after: {helmet_count - removed_instances}")
    print(f"Projected ratio after: {(helmet_count - removed_instances) / no_helmet_count:.1f}:1")

    if dry_run:
        print("\nDRY RUN — no files changed. Set dry_run=False to apply.")
        return

    # Backup before removing (so this is reversible)
    BACKUP_IMG.mkdir(parents=True, exist_ok=True)
    BACKUP_LBL.mkdir(parents=True, exist_ok=True)

    removed = 0
    for lbl_file in files_to_remove:
        # Find matching image
        img_file = None
        for ext in [".jpg", ".png", ".jpeg"]:
            candidate = TRAIN_IMG / (lbl_file.stem + ext)
            if candidate.exists():
                img_file = candidate
                break

        # Move to backup (not delete — reversible)
        shutil.move(str(lbl_file), BACKUP_LBL / lbl_file.name)
        if img_file:
            shutil.move(str(img_file), BACKUP_IMG / img_file.name)
        removed += 1

    print(f"\nMoved {removed} files to backup folders:")
    print(f"  {BACKUP_LBL}")
    print(f"  {BACKUP_IMG}")
    print("\nRe-run verify_dataset.py to confirm new distribution")

if __name__ == "__main__":
    random.seed(RANDOM_SEED)
    
    # Dry run first to preview what will happen
    fix_imbalance(dry_run=True)
    
    print("\n" + "="*50)
    confirm = input("Apply changes? (yes/no): ").strip().lower()
    if confirm == "yes":
        fix_imbalance(dry_run=False)
    else:
        print("Aborted. No changes made.")