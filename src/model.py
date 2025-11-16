import tensorflow as tf
from tensorflow.keras import layers, models

def build_model(img_size=128, num_classes=2):
    # Lightweight MobileNetV2 feature extractor
    base = tf.keras.applications.MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights='imagenet'
    )

    # Freeze base model for fast training
    base.trainable = False

    inputs = layers.Input(shape=(img_size, img_size, 3))

    # Preprocess input (MobileNet expects 0–255 then normalization)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs * 255.0)

    # Feature extraction
    x = base(x, training=False)

    # Global pooling
    x = layers.GlobalAveragePooling2D()(x)

    # Optional regularization
    x = layers.Dropout(0.3)(x)

    # Final classification layer
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)

    # Compile with fast & safe settings
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Debug summary when running this file directly
if __name__ == "__main__":
    m = build_model()
    m.summary()
