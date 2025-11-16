import os
import argparse
import tensorflow as tf
from tensorflow.keras.preprocessing import image_dataset_from_directory
from model import build_model

def main(data_dir='data', img_size=128, batch_size=32, epochs=3, model_dir='models'):
    AUTOTUNE = tf.data.AUTOTUNE

    # Load dataset
    train_ds = image_dataset_from_directory(
        os.path.join(data_dir, "train"),
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode='int',
        color_mode='rgb'
    )

    val_ds = image_dataset_from_directory(
        os.path.join(data_dir, "val"),
        image_size=(img_size, img_size),
        batch_size=batch_size,
        label_mode='int',
        color_mode='rgb'
    )

    # Preprocessing
    def norm(x, y):
        x = tf.image.rgb_to_grayscale(tf.cast(x, tf.float32))
        x = tf.image.resize(x, (img_size, img_size))
        x = x / 255.0
        x = tf.repeat(x, repeats=3, axis=-1)
        return x, y

    # Optimize pipeline
    train_ds = train_ds.unbatch().map(norm, num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.cache().shuffle(500).batch(batch_size).prefetch(AUTOTUNE)

    val_ds = val_ds.unbatch().map(norm, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.cache().batch(batch_size).prefetch(AUTOTUNE)

    # Build model
    model = build_model(img_size=img_size, num_classes=2)

    os.makedirs(model_dir, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(model_dir, "xray_model.h5"),
            save_best_only=True
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=2,
            restore_best_weights=True
        )
    ]

    # Train
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks)
    print("Saved model to:", os.path.join(model_dir, "xray_model.h5"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--model_dir", type=str, default="models")
    args = parser.parse_args()
    main(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        model_dir=args.model_dir
    )
