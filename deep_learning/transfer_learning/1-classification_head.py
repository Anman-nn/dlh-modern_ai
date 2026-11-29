#!/usr/bin/env python3
"""Transfer Learning for Computer Vision
"""

from tensorflow import keras


def add_classification_head(base_model, num_classes):
    """Attach a classification head to a feature extractor."""
    x = keras.layers.Dense(units=128, activation="relu")(base_model.output)
    outputs = keras.layers.Dense(
        units=num_classes,
        activation="softmax",
    )(x)

    return keras.Model(inputs=base_model.input, outputs=outputs)
