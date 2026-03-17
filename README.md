# Fine-Grained Vehicle Model Classification (TensorFlow CNN)

This project trains a fine-grained image classifier for vehicle make/model recognition using TensorFlow CNN models.

It expects your dataset in this format:

```
DATASET_ROOT/
  Audi_A4/
    img1.jpg
    img2.jpg
  BMW_3Series/
    img1.jpg
  ... 48 class folders in total
```

It also supports an already split dataset format:

```
SPLITED_DATASET/
  train/
    Audi_A4/
      img1.jpg
    ...
  test/
    Audi_A4/
      img2.jpg
    ...
```

If your dataset comes from the ZIP shown in your screenshot, extract it and use:

`C:/Users/lokes/Downloads/hj3vvx5946-1/Splited_dataset`

## 1) Install TensorFlow dependencies

```bash
pip install -r requirements_tf.txt
```

## 2) Train (TensorFlow CNN)

```bash
python train_tf_cnn.py --data-dir "D:/Self_Learning/Datasets" --output-dir "./outputs_tf" --model mobilenetv2 --epochs 25 --batch-size 32
```

Example for your split dataset in Downloads:

```bash
python train_tf_cnn.py --data-dir "C:/Users/lokes/Downloads/hj3vvx5946-1/Splited_dataset" --output-dir "./outputs_tf" --model mobilenetv2 --epochs 25 --batch-size 32
```

Available CNN model choices:

- `mobilenetv2` (default, transfer learning + fine-tuning)
- `simple_cnn` (from-scratch baseline CNN)

Example with from-scratch CNN:

```bash
python train_tf_cnn.py --data-dir "C:/Users/lokes/Downloads/hj3vvx5946-1/Splited_dataset" --output-dir "./outputs_tf_simple" --model simple_cnn --epochs 35 --batch-size 32
```

## 3) Predict on a single image

```bash
python predict_tf_cnn.py --model-path "./outputs_tf/best_model.keras" --labels-path "./outputs_tf/labels.json" --image "path/to/image.jpg" --topk 5
```

## Notes

- If `train/` and `test/` are present, they are used directly as train/validation.
- If not present, the script uses an automatic split from class folders using `--val-ratio`.
- Best model is saved as `best_model.keras`.
- Final model is saved as `last_model.keras`.
- Class names and metadata are saved in `labels.json`.
