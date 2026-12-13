#!/usr/bin/env python3
"""Computer Vision Applications
"""

import albumentations as A
import numpy as np


def basic_aug(image, bboxes, labels):
    """Augment an image and its Pascal VOC bounding boxes."""
    transform = A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Affine(
                translate_percent=0.1,
                scale=0.1,
                rotate=(-30, 0),
                p=0.5,
            ),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            label_fields=["labels"],
        ),
        seed=42,
    )

    result = transform(image=image, bboxes=bboxes, labels=labels)

    augmented_bboxes = np.asarray(
        result["bboxes"], dtype=np.float32
    ).reshape(-1, 4)
    augmented_labels = [int(label) for label in result["labels"]]

    return result["image"], augmented_bboxes, augmented_labels
