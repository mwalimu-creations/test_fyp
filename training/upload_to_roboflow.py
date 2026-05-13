# training/upload_to_roboflow.py
from roboflow import Roboflow
from pathlib import Path

rf = Roboflow(api_key="eJ1z5GtnrskKNT0AkuDx")

workspaceId = "davids-workspace-ejczr"
projectId   = "visual-representation"

project = rf.workspace(workspaceId).project(projectId)

def upload_split(split: str):
    img_dir = Path(f"datasets/final/images/{split}")
    lbl_dir = Path(f"datasets/final/labels/{split}")

    images = sorted(img_dir.glob("*.[jp][pn]g"))
    print(f"\nUploading {split} split — {len(images)} images...")

    uploaded = skipped = failed = 0

    for i, img_path in enumerate(images):
        lbl_path = lbl_dir / (img_path.stem + ".txt")

        if not lbl_path.exists():
            skipped += 1
            continue

        try:
            project.upload(
                image_path=str(img_path),
                annotation_path=str(lbl_path),      
                annotation_labelmap={               
                    "0": "motorcycle_with_rider",
                    "1": "helmet",
                    "2": "no_helmet",
                    "3": "car",
                    "4": "bus",
                    "5": "truck",
                },
                split=split,
                num_retry_uploads=3,
                is_prediction=False,                
                overwrite=True,
            )
            uploaded += 1

            if uploaded % 50 == 0:
                print(f"  [{split}] {uploaded}/{len(images)} uploaded...")

        except Exception as e:
            print(f"  FAILED: {img_path.name} — {e}")
            failed += 1

    print(f"  [{split}] Done — uploaded: {uploaded}, skipped: {skipped}, failed: {failed}")


upload_split("train")
upload_split("val")
