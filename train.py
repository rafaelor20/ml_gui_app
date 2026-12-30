import os
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import Sequential, datasets, layers, models, optimizers
from tensorflow.keras.utils import to_categorical


def get_config():
    return {
        "base_model_path": os.getenv("BASE_MODEL_PATH", "").strip(),
        "output_model_path": os.getenv("OUTPUT_MODEL_PATH", "baseline_retrained.h5").strip(),
        "epochs": int(os.getenv("EPOCHS", "10")),
        "batch_size": int(os.getenv("BATCH_SIZE", "32")),
        "learning_rate": float(os.getenv("LEARNING_RATE", "0.001")),
        "validation_split": float(os.getenv("VALIDATION_SPLIT", "0.1")),
        "max_train_samples": int(os.getenv("MAX_TRAIN_SAMPLES", "0")),
        "random_seed": int(os.getenv("RANDOM_SEED", "42")),
    }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def build_model(learning_rate: float):
    model = Sequential([
        layers.Conv2D(32, 3, activation="relu", padding="same", input_shape=(32, 32, 3)),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Conv2D(32, 5, activation="relu", padding="same"),
        layers.MaxPooling2D(pool_size=(2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation="relu"),
        layers.Dense(10),
        layers.Softmax(),
    ])
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_data(max_train_samples: int):
    (x_train, y_train), (x_test, y_test) = datasets.cifar10.load_data()

    if max_train_samples > 0:
        x_train = x_train[:max_train_samples]
        y_train = y_train[:max_train_samples]

    x_train = x_train / 255.0
    x_test = x_test / 255.0
    y_train = to_categorical(y_train, num_classes=10)
    y_test = to_categorical(y_test, num_classes=10)

    return (x_train, y_train), (x_test, y_test)


def main():
    cfg = get_config()

    if not 0.0 <= cfg["validation_split"] < 1.0:
        raise ValueError("VALIDATION_SPLIT must be >= 0.0 and < 1.0")
    if cfg["epochs"] <= 0:
        raise ValueError("EPOCHS must be greater than 0")
    if cfg["batch_size"] <= 0:
        raise ValueError("BATCH_SIZE must be greater than 0")

    print("=== Retraining Configuration ===")
    for key, value in cfg.items():
        if key == "base_model_path" and not value:
            display = "(none - train from scratch)"
        elif key == "max_train_samples" and value == 0:
            display = "0 (full dataset)"
        else:
            display = value
        print(f"  {key.upper()}: {display}")
    print("================================")

    set_seed(cfg["random_seed"])

    (x_train, y_train), (x_test, y_test) = load_data(cfg["max_train_samples"])
    print(f"Loaded {len(x_train)} training samples and {len(x_test)} test samples.")

    if cfg["base_model_path"]:
        if not os.path.exists(cfg["base_model_path"]):
            raise FileNotFoundError(f"BASE_MODEL_PATH not found: {cfg['base_model_path']}")
        print(f"Loading existing model for fine-tuning: {cfg['base_model_path']}")
        model = models.load_model(cfg["base_model_path"])
        model.compile(
            optimizer=optimizers.Adam(learning_rate=cfg["learning_rate"]),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
    else:
        print("Building new model from scratch.")
        model = build_model(cfg["learning_rate"])

    model.summary()

    start_time = time.time()
    history = model.fit(
        x_train,
        y_train,
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        validation_split=cfg["validation_split"],
    )
    elapsed = time.time() - start_time

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)

    output_dir = os.path.dirname(cfg["output_model_path"])
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    model.save(cfg["output_model_path"])

    print("\n=== Training Complete ===")
    print(f"  Duration:       {elapsed:.1f}s")
    print(f"  Train Accuracy: {history.history['accuracy'][-1]:.4f}")
    print(f"  Train Loss:     {history.history['loss'][-1]:.4f}")
    if "val_accuracy" in history.history:
        print(f"  Val Accuracy:   {history.history['val_accuracy'][-1]:.4f}")
        print(f"  Val Loss:       {history.history['val_loss'][-1]:.4f}")
    print(f"  Test Accuracy:  {test_acc:.4f}")
    print(f"  Test Loss:      {test_loss:.4f}")
    print(f"  Saved Model:    {cfg['output_model_path']}")


if __name__ == "__main__":
    main()
