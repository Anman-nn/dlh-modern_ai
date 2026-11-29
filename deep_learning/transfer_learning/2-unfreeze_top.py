#!/usr/bin/env python3
"""Transfer Learning for Computer Vision
"""

from tensorflow import keras


def unfreeze_top_layers(model, n_layers):
    """Unfreeze the last n_layers of the base model."""
    base_model = model.layers[1]

    base_model.trainable = True
    first_trainable = len(base_model.layers) - n_layers

    for index, layer in enumerate(base_model.layers):
        layer.trainable = index >= first_trainable

    return None
