#!/usr/bin/env python3
"""Transfer Learning for Computer Vision
"""

import tensorflow as tf
import tensorflow_datasets as tfds


def train_transfer_model():
    """Train a classifier in two phases and save the best validation model."""
    keras = tf.keras
    keras.utils.set_random_seed(42)
    image_size = (224, 224)
    model_path = "caltech101_model.h5"

    (train, validation), info = tfds.load(
        "caltech101",
        split=["train[:80%]+test[:80%]", "train[80%:]+test[80%:]"],
        as_supervised=True,
        with_info=True,
    )

    def resize(image, label):
        return tf.image.resize(image, image_size), label

    train = train.shuffle(4096, seed=42)
    train = train.map(resize, num_parallel_calls=tf.data.AUTOTUNE)
    train = train.batch(32).prefetch(tf.data.AUTOTUNE)
    validation = validation.map(resize, num_parallel_calls=tf.data.AUTOTUNE)
    validation = validation.batch(32).prefetch(tf.data.AUTOTUNE)

    augmentation = keras.Sequential([
        keras.layers.RandomFlip("horizontal", seed=42),
        keras.layers.RandomRotation(0.15, seed=42),
        keras.layers.RandomZoom(0.15, seed=42),
        keras.layers.RandomContrast(0.1, seed=42),
    ])
    base_model = keras.applications.MobileNetV2(
        include_top=False, weights="imagenet", input_shape=(*image_size, 3)
    )
    base_model.trainable = False

    inputs = keras.Input(shape=(*image_size, 3))
    x = augmentation(inputs)
    # MobileNetV2 preprocess_input rescales [0, 255] to [-1, 1].
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(x)
    x = base_model(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    x = keras.layers.Dropout(0.2, seed=42)(x)
    outputs = keras.layers.Dense(
        info.features["label"].num_classes, activation="softmax"
    )(x)
    model = keras.Model(inputs, outputs)

    checkpoint = keras.callbacks.ModelCheckpoint(
        model_path, monitor="val_accuracy", mode="max", save_best_only=True
    )

    def fit_phase(learning_rate, epochs):
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        model.fit(
            train,
            validation_data=validation,
            epochs=epochs,
            callbacks=[
                checkpoint,
                keras.callbacks.EarlyStopping(
                    monitor="val_accuracy", mode="max", patience=5,
                    restore_best_weights=True,
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor="val_loss", factor=0.5, patience=2,
                ),
            ],
        )

    fit_phase(learning_rate=1e-3, epochs=25)

    base_model.trainable = True
    first_trainable = len(base_model.layers) - 30
    for index, layer in enumerate(base_model.layers):
        layer.trainable = (
            index >= first_trainable
            and not isinstance(layer, keras.layers.BatchNormalization)
        )

    fit_phase(learning_rate=1e-5, epochs=25)
    print(f"Best validation accuracy: {float(checkpoint.best):.2%}")


if __name__ == "__main__":
    train_transfer_model()