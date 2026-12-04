"""tf.data pipelines. Resize -> 224x224, normalise pixels to [0,1]. Augmentation is a separate
layer that is only active during training (flip, rotation, zoom, brightness, contrast, shift/crop)."""
import tensorflow as tf
from tensorflow.keras import layers

import config

AUTOTUNE = tf.data.AUTOTUNE


def make_dataset(split: str, shuffle: bool = False, batch_size: int = config.BATCH_SIZE):
    """Return a batched dataset of (images float32 in [0,1] shape (B,224,224,3), labels float32 (B,1))."""
    ds = tf.keras.utils.image_dataset_from_directory(
        config.CLS_DATA_DIR / split,
        labels="inferred", label_mode="binary", class_names=config.CLASS_NAMES,  # bird=0, drone=1
        image_size=config.IMG_SIZE, batch_size=batch_size, shuffle=shuffle, seed=config.SEED)
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y), num_parallel_calls=AUTOTUNE)  # normalise 0-1
    return ds.prefetch(AUTOTUNE)


def build_augmentation(name: str = "augmentation"):
    """Active ONLY when the model is called with training=True (automatic inside model.fit)."""
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(height_factor=(-0.2, 0.2)),           # zoom in/out up to 20%
        layers.RandomTranslation(0.1, 0.1),                      # acts like random cropping
        layers.RandomBrightness(0.2, value_range=(0.0, 1.0)),   # value_range matters: data is 0-1
        layers.RandomContrast(0.2),
    ], name=name)
