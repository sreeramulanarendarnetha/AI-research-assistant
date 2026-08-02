"""
Builds, trains, and persists a TensorFlow/Keras text classification model
that categorizes documents into predefined technology domains.
"""
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from config.settings import settings
from src.ml.dataset_prep import load_dataset, split_dataset, get_label_list


def build_model(train_texts, num_classes: int, vocab_size: int = 10000, max_len: int = 200):
    """Builds an end-to-end text classification model with an internal
    TextVectorization layer, so raw strings can be passed at inference time."""
    vectorize_layer = layers.TextVectorization(
        max_tokens=vocab_size,
        output_mode="int",
        output_sequence_length=max_len,
    )
    vectorize_layer.adapt(train_texts)

    model = models.Sequential([
        layers.Input(shape=(1,), dtype=tf.string),
        vectorize_layer,
        layers.Embedding(vocab_size, 64, mask_zero=True),
        layers.GlobalAveragePooling1D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_save(epochs: int = 10, batch_size: int = 8):
    df = load_dataset()
    labels = get_label_list(df)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    train_df, test_df = split_dataset(df)

    train_texts = train_df["text"].astype(str).to_numpy()
    train_labels = np.array([label_to_idx[l] for l in train_df["label"]])
    test_texts = test_df["text"].astype(str).to_numpy()
    test_labels = np.array([label_to_idx[l] for l in test_df["label"]])

    model = build_model(train_texts, num_classes=len(labels))

    model.fit(
        train_texts,
        train_labels,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2 if len(train_texts) >= 10 else 0.0,
        verbose=2,
    )

    if len(test_texts) > 0:
        loss, acc = model.evaluate(test_texts, test_labels, verbose=0)
        print(f"Test accuracy: {acc:.3f} | Test loss: {loss:.3f}")

    import os
    os.makedirs(os.path.dirname(settings.model_path), exist_ok=True)
    model.save(settings.model_path)

    with open(settings.labels_path, "w") as f:
        json.dump(labels, f)

    print(f"Model saved to {settings.model_path}")
    print(f"Labels saved to {settings.labels_path}")
    return model, labels


if __name__ == "__main__":
    train_and_save()
