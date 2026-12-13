#!/usr/bin/env python3
"""Computer Vision Applications
"""

from ultralytics import YOLO


def train_with_augmentation(
    data,
    model_path="yolov8n.pt",
    epochs=100,
    imgsz=640,
    batch=16,
    augmentation=False,
    yolo_aug_params=None,
    albumentations_transforms=None,
    save=False,
    plots=False,
    verbose=False,
):
    """Train a YOLO detector and return the model and training result."""
    disabled_native_aug = dict.fromkeys(
        (
            "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale",
            "shear", "perspective", "flipud", "fliplr", "bgr", "mosaic",
            "mixup", "cutmix", "copy_paste",
        ),
        0.0,
    )

    if albumentations_transforms is not None:
        aug_options = {
            **disabled_native_aug,
            "augmentations": albumentations_transforms,
        }
    elif yolo_aug_params is not None:
        aug_options = dict(yolo_aug_params)
    elif augmentation:
        aug_options = {}
    else:
        aug_options = {
            **disabled_native_aug,
            "auto_augment": None,
            "erasing": 0.0,
        }

    train_size = max(imgsz) if isinstance(imgsz, tuple) else imgsz

    model = YOLO(model_path)
    results = model.train(
        data=data,
        epochs=epochs,
        imgsz=train_size,
        batch=batch,
        save=save,
        plots=plots,
        verbose=verbose,
        **aug_options,
    )
    return model, results
