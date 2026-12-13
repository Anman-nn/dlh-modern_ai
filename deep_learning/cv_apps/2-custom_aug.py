#!/usr/bin/env python3
"""Computer Vision Applications
"""

import albumentations as A
import numpy as np


def custom_aug(image, bboxes, labels):
    """Apply motion blur and one optional distortion."""
    transform = A.Compose(
        [
            A.MotionBlur(blur_limit=5, p=0.9),
            A.OneOf(
                [
                    A.ElasticTransform(alpha=1, sigma=50, p=0.2),
                    A.OpticalDistortion(distort_limit=0.05, p=0.2),
                ],
                p=0.9,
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
