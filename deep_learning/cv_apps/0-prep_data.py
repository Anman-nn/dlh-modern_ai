#!/usr/bin/env python3
"""Computer Vision Applications
"""

from pathlib import Path
from shutil import copy2
import xml.etree.ElementTree as ET

voc_dir = Path(r"c:\Users\Lenovo\Downloads\VOCdevkit\VOC2012")
output_dir = Path("datasets/detection")
class_ids = {"person": 0, "car": 1, "bicycle": 2}

for split, samples in [("train", "train_samples.txt"), ("val", "val_samples.txt")]:
    images_dir = output_dir / "images" / split
    labels_dir = output_dir / "labels" / split
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    for name in Path(samples).read_text(encoding="utf-8-sig").split():
        image_id = Path(name).stem
        root = ET.parse(voc_dir / "Annotations" / f"{image_id}.xml").getroot()
        width = int(root.findtext("size/width"))
        height = int(root.findtext("size/height"))
        rows = []

        for obj in root.findall("object"):
            label = obj.findtext("name")
            if label not in class_ids:
                continue

            box = obj.find("bndbox")
            x1 = int(box.findtext("xmin")) - 1
            y1 = int(box.findtext("ymin")) - 1
            x2 = int(box.findtext("xmax"))
            y2 = int(box.findtext("ymax"))

            xc, yc = (x1 + x2) / (2 * width), (y1 + y2) / (2 * height)
            w, h = (x2 - x1) / width, (y2 - y1) / height
            rows.append(f"{class_ids[label]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        copy2(voc_dir / "JPEGImages" / f"{image_id}.jpg", images_dir)
        (labels_dir / f"{image_id}.txt").write_text(
            "".join(row + "\n" for row in rows), encoding="utf-8"
        )
