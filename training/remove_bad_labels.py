# training/fix_bad_labels.py
"""
Removes lines with polygon annotations (more than 5 values) from label files.
These are segmentation annotations accidentally included in a detection dataset.
"""
from pathlib import Path

def fix_split(split: str):
    lbl_dir = Path(f"datasets/final/labels/{split}")
    fixed = 0
    removed_files = 0

    for lbl_file in lbl_dir.glob("*.txt"):
        lines = lbl_file.read_text().strip().splitlines()
        good_lines = []
        had_bad = False

        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) == 5:
                good_lines.append(line)  
            else:
                had_bad = True          

        if had_bad:
            if good_lines:
                lbl_file.write_text("\n".join(good_lines))
                fixed += 1
                print(f"  Fixed: {lbl_file.name} ({len(lines) - len(good_lines)} bad lines removed)")
            else:
                img_dir = Path(f"datasets/final/images/{split}")
                for ext in [".jpg", ".png", ".jpeg"]:
                    img_path = img_dir / (lbl_file.stem + ext)
                    if img_path.exists():
                        img_path.unlink()
                        print(f"  Removed image: {img_path.name}")
                lbl_file.unlink()
                removed_files += 1
                print(f"  Removed label: {lbl_file.name} (no valid lines)")

    print(f"\n[{split}] Fixed: {fixed} files, Removed entirely: {removed_files} files")

if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        print(f"\n--- {split} ---")
        fix_split(split)