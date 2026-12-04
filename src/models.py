"""Model definitions. All models take float images in [0,1] (as required by the brief). Pretrained
backbones expect different ranges, so a small adapter layer converts [0,1] -> what each backbone wants."""
import tensorflow as tf
from tensorflow.keras import layers, models

import config
from src.data_loader import build_augmentation

INPUT_SHAPE = (*config.IMG_SIZE, 3)


def build_custom_cnn() -> tf.keras.Model:
    inp = layers.Input(INPUT_SHAPE)
    x = build_augmentation()(inp)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name="custom_cnn")


def _backbone(name: str):
    kw = dict(include_top=False, weights="imagenet", input_shape=INPUT_SHAPE)  # downloads weights on first use
    if name == "MobileNetV2":
        return tf.keras.applications.MobileNetV2(**kw), layers.Rescaling(2.0, offset=-1.0, name="to_minus1_1")
    if name == "EfficientNetB0":   # Keras EfficientNet has built-in normalisation and wants 0-255
        return tf.keras.applications.EfficientNetB0(**kw), layers.Rescaling(255.0, name="to_0_255")
    if name == "ResNet50":         # wants 0-255 minus ImageNet channel means (RGB order used here)
        adapter = models.Sequential([layers.Rescaling(255.0),
                                     layers.Normalization(mean=[123.68, 116.779, 103.939], variance=[1.0, 1.0, 1.0])],
                                    name="resnet_adapter")
        return tf.keras.applications.ResNet50(**kw), adapter
    raise ValueError(f"unknown backbone {name}")


def build_transfer_model(name: str):
    """Returns (model, backbone). Backbone starts frozen; call unfreeze_backbone() for fine-tuning."""
    base, adapter = _backbone(name)
    base.trainable = False
    inp = layers.Input(INPUT_SHAPE)
    x = build_augmentation()(inp)
    x = adapter(x)
    x = base(x, training=False)              # keeps BatchNorm statistics frozen
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return models.Model(inp, out, name=name.lower()), base


def unfreeze_backbone(base: tf.keras.Model, n_last: int = 30):
    base.trainable = True
    for layer in base.layers[:-n_last]:
        layer.trainable = False
    for layer in base.layers:                 # never train BatchNorm statistics while fine-tuning
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def build_model(name: str):
    if name.lower() in ("custom", "custom_cnn"):
        return build_custom_cnn(), None
    return build_transfer_model(name)
