#!/usr/bin/env python3
"""Transfer Learning for Computer Vision
"""

import tensorflow as tf


def build_data_augmentation():
    """Build a seeded image augmentation pipeline"""
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=42),
        tf.keras.layers.RandomRotation(0.15, seed=42),
        tf.keras.layers.RandomZoom(0.15, seed=42),
        tf.keras.layers.RandomContrast(0.1, seed=42),
    ])
