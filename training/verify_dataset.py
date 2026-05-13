import cv2
import numpy as np
from pathlib import Path
import random

CLASS_NAMES = {
    0: 'motorcycle_with_rider',
    1: 'helmet',
    2: 'no_helmet',
    3: 'car',
    4: 'bus',
    5: 'truck',
}

COLORS = {
    0: (0, 165, 255),
    1: (0, 255, 0),
    2: (0, 0, 255),
    3: (255, 0, 0),
    4: (255, 255, 0),
    5: (255, 0, 255),
}


def draw_labels(img_path: Path, label_path: Path) -> np.ndarray:
    img = cv2.imread(str(img_path))
    if img is None:
        return np.zeros((480, 640, 3), dtype=np.uint8)
    h, w = img.shape[:2]

    if not label_path.exists():
        return img

    for line in label_path.read_text().strip().splitlines():
        if not line.strip():
            continue

        parts = line.split()
        if len(parts) != 5:
            print(f"WARNING: Bad label line in {label_path}: {line}")
            continue

        parts = list(map(float, line.split()))

        cls_id = int(parts[0])
        cx, cy, bw, bh = parts[1], parts[2], parts[3], parts[4]

        x1 = int((cx - bw / 2) * w)
        y1 = int((cy - bh / 2) * h)
        x2 = int((cx + bw / 2) * w)
        y2 = int((cy + bh / 2) * h)

        color = COLORS.get(cls_id, (255, 255, 255))
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            img,
            CLASS_NAMES.get(cls_id, f"cls_{cls_id}"),
            (x1, max(y1 - 6, 10)),      # prevent label going above image edge
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, color, 1
        )
    return img


def verify(split: str = "train", n_samples: int = 16):
    img_dir = Path(f"datasets/final/images/{split}")
    lbl_dir = Path(f"datasets/final/labels/{split}")

    if not img_dir.exists():
        print(
            f"ERROR: {img_dir} does not exist. Check your merged dataset path.")
        return

    if not lbl_dir.exists():
        print(
            f"ERROR: {lbl_dir} does not exist. Check your merged labels path.")
        return

    all_images = (
        list(img_dir.glob("*.jpg")) +
        list(img_dir.glob("*.jpeg")) +
        list(img_dir.glob("*.png")) +
        list(img_dir.glob("*.JPG")) +
        list(img_dir.glob("*.JPEG")) +
        list(img_dir.glob("*.PNG"))
    )

    if not all_images:
        print(f"ERROR: No images found in {img_dir}")
        return

    class_counts = {k: 0 for k in CLASS_NAMES}
    total_images = 0
    images_per_class = {k: 0 for k in CLASS_NAMES}

    for lbl_file in lbl_dir.glob("*.txt"):
        if not lbl_file.read_text().strip():
            continue
        total_images += 1
        seen_in_image = set()
        for line in lbl_file.read_text().strip().splitlines():
            if not line.strip():
                continue
            cls_id = int(line.split()[0])
            class_counts[cls_id] = class_counts.get(cls_id, 0) + 1
            seen_in_image.add(cls_id)
        for cls_id in seen_in_image:
            images_per_class[cls_id] = images_per_class.get(cls_id, 0) + 1

    print(f"\nDataset split: {split}")
    print(f"Total labelled images: {total_images}")
    print(f"\n{'Class':<25} {'Instances':>10} {'Images':>10}")

    for cls_id, name in CLASS_NAMES.items():
        instances = class_counts.get(cls_id, 0)
        imgs = images_per_class.get(cls_id, 0)
        print(f"  {name:<23} {instances:>10} {imgs:>10}")

    helmet_count = class_counts.get(1, 0)
    no_helmet_count = class_counts.get(2, 0)
    if helmet_count > 0 and no_helmet_count > 0:
        ratio = helmet_count / no_helmet_count
        if ratio > 2.0:
            print(
                f"\nWARNING: helmet/no_helmet ratio is {ratio:.1f}:1 — consider augmenting no_helmet")
        elif ratio < 0.5:
            print(
                f"\nWARNING: no_helmet/helmet ratio is {1/ratio:.1f}:1 — consider augmenting helmet")
        else:
            print(f"\nOK: helmet/no_helmet ratio is {ratio:.1f}:1")

    samples = random.sample(all_images, min(n_samples, len(all_images)))
    grid_imgs = []
    for p in samples:
        lbl_path = lbl_dir / (p.stem + ".txt")
        annotated = draw_labels(p, lbl_path)
        target_h = 300
        scale = target_h / annotated.shape[0]
        target_w = int(annotated.shape[1] * scale)
        grid_imgs.append(cv2.resize(annotated, (target_w, target_h)))

    max_w = max(i.shape[1] for i in grid_imgs)
    padded = []
    for img in grid_imgs:
        pad_w = max_w - img.shape[1]
        padded.append(np.pad(img, ((0, 0), (0, pad_w), (0, 0))))

    cols = 4
    rows = [padded[i:i + cols] for i in range(0, len(padded), cols)]
    last_row = rows[-1]
    while len(last_row) < cols:
        last_row.append(np.zeros((300, max_w, 3), dtype=np.uint8))
    grid = np.vstack([np.hstack(r) for r in rows])

    out_path = f"verify_{split}.jpg"
    cv2.imwrite(out_path, grid)
    print(f"\nVerification grid saved to {out_path}")
    print("Check: orange=motorcycle, green=helmet, red=no_helmet, blue=car, cyan=bus, magenta=truck")


if __name__ == "__main__":
    verify("train")
    verify("val")
    verify('test')
