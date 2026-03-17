import argparse
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image


def load_artifacts(model_path, labels_path):
    model = keras.models.load_model(model_path)
    with open(labels_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return model, metadata


def preprocess_image(image_path, img_size):
    image = Image.open(image_path).convert("RGB")
    image = image.resize((img_size, img_size))
    arr = np.asarray(image).astype(np.float32)
    arr = np.expand_dims(arr, axis=0)
    return arr


def main(args):
    model, metadata = load_artifacts(args.model_path, args.labels_path)
    class_names = metadata["class_names"]
    img_size = int(metadata["img_size"])

    x = preprocess_image(args.image, img_size)
    probs = model.predict(x, verbose=0)[0]

    topk = min(args.topk, len(class_names))
    top_indices = np.argsort(probs)[::-1][:topk]

    print(f"Image: {Path(args.image).resolve()}")
    print("Top predictions:")
    for idx in top_indices:
        print(f"  {class_names[idx]}: {probs[idx]:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inference for Keras CNN vehicle classifier")
    parser.add_argument("--model-path", type=str, required=True, help="Path to .keras model")
    parser.add_argument("--labels-path", type=str, required=True, help="Path to labels.json")
    parser.add_argument("--image", type=str, required=True, help="Path to image file")
    parser.add_argument("--topk", type=int, default=5, help="Top-k predictions")
    main(parser.parse_args())
