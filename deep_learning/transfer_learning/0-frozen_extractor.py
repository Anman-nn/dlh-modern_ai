#!/usr/bin/env python3
"""Transfer Learning for Computer Vision
"""

from tensorflow import keras


def build_feature_extractor():
    """Build a feature extractor"""
    input_shape = (224, 224, 3)

    base_model = keras.applications.MobileNetV2(
        weights="imagenet",
        input_shape=input_shape,
        include_top=False,
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = base_model(inputs, training=False)
    features = keras.layers.GlobalAveragePooling2D()(x)

    return keras.Model(inputs=inputs, outputs=features)
