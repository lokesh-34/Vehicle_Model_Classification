import argparse
import json
import os
from pathlib import Path

import keras


def ensure_data_layout(data_dir: Path):
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    has_split = train_dir.exists() and test_dir.exists()
    return has_split, train_dir, test_dir


def make_datasets(args):
    data_dir = Path(args.data_dir)
    has_split, train_dir, test_dir = ensure_data_layout(data_dir)

    if has_split:
        train_ds = keras.utils.image_dataset_from_directory(
            train_dir,
            labels="inferred",
            label_mode="int",
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            shuffle=True,
            seed=args.seed,
        )
        class_names = train_ds.class_names

        val_ds = keras.utils.image_dataset_from_directory(
            test_dir,
            labels="inferred",
            label_mode="int",
            class_names=class_names,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
            shuffle=False,
        )
        split_mode = "pre-split (train/test)"
    else:
        train_ds = keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            validation_split=args.val_ratio,
            subset="training",
            seed=args.seed,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
        )
        class_names = train_ds.class_names

        val_ds = keras.utils.image_dataset_from_directory(
            data_dir,
            labels="inferred",
            label_mode="int",
            validation_split=args.val_ratio,
            subset="validation",
            seed=args.seed,
            image_size=(args.img_size, args.img_size),
            batch_size=args.batch_size,
        )
        split_mode = "auto-split"

    train_ds = train_ds.prefetch(buffer_size=1)
    val_ds = val_ds.prefetch(buffer_size=1)

    return train_ds, val_ds, class_names, split_mode


def build_simple_cnn(input_shape, num_classes, dropout):
    inputs = keras.Input(shape=input_shape)

    x = keras.layers.Rescaling(1.0 / 255)(inputs)
    x = keras.layers.RandomFlip("horizontal")(x)
    x = keras.layers.RandomRotation(0.05)(x)
    x = keras.layers.RandomZoom(0.1)(x)

    for filters in [32, 64, 128, 256]:
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        x = keras.layers.MaxPooling2D()(x)

    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)

    return keras.Model(inputs, outputs, name="simple_cnn")


def build_mobilenetv2(input_shape, num_classes, dropout):
    data_augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.05),
            keras.layers.RandomZoom(0.1),
        ],
        name="augmentation",
    )

    base = keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False

    inputs = keras.Input(shape=input_shape)
    x = data_augmentation(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(dropout)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="mobilenetv2_transfer")

    return model, base


def compile_model(model, lr):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )


def main(args):
    keras.utils.set_random_seed(args.seed)
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, class_names, split_mode = make_datasets(args)
    num_classes = len(class_names)
    input_shape = (args.img_size, args.img_size, 3)

    print(f"Keras version: {keras.__version__}")
    print(f"Split mode: {split_mode}")
    print(f"Classes: {num_classes}")

    if args.model == "simple_cnn":
        model = build_simple_cnn(input_shape, num_classes, args.dropout)
        compile_model(model, args.lr)
    else:
        model, base_model = build_mobilenetv2(input_shape, num_classes, args.dropout)
        compile_model(model, args.lr)

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "best_model.keras"),
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=args.patience,
            mode="max",
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=max(2, args.patience // 2),
            verbose=1,
        ),
        keras.callbacks.CSVLogger(str(output_dir / "history.csv"), append=False),
    ]

    model.summary()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    if args.model == "mobilenetv2":
        # Fine-tune top MobileNetV2 layers for better fine-grained performance.
        base_model.trainable = True
        for layer in base_model.layers[:-args.finetune_layers]:
            layer.trainable = False

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=args.finetune_lr),
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=["accuracy"],
        )

        print(f"Starting fine-tuning for {args.finetune_epochs} epochs")
        model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs + args.finetune_epochs,
            initial_epoch=args.epochs,
            callbacks=callbacks,
        )

    eval_loss, eval_acc = model.evaluate(val_ds, verbose=1)
    print(f"Final validation loss: {eval_loss:.4f}")
    print(f"Final validation accuracy: {eval_acc:.4f}")

    model.save(str(output_dir / "last_model.keras"))

    with open(output_dir / "labels.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": class_names,
                "img_size": args.img_size,
                "model": args.model,
                "split_mode": split_mode,
                "best_val_accuracy": max(history.history.get("val_accuracy", [0.0])),
            },
            f,
            indent=2,
        )

    print(f"Saved outputs in: {output_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keras CNN training for vehicle classification")
    parser.add_argument("--data-dir", type=str, required=True, help="Dataset root path")
    parser.add_argument("--output-dir", type=str, default="./outputs_tf", help="Output directory")
    parser.add_argument("--model", type=str, default="mobilenetv2", choices=["simple_cnn", "mobilenetv2"], help="CNN model")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--epochs", type=int, default=25, help="Initial training epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="Validation split ratio when no train/test folders")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--finetune-epochs", type=int, default=8, help="Extra fine-tuning epochs (mobilenetv2)")
    parser.add_argument("--finetune-lr", type=float, default=1e-4, help="Fine-tuning learning rate")
    parser.add_argument("--finetune-layers", type=int, default=40, help="Number of trainable layers at top of MobileNetV2")

    main(parser.parse_args())
