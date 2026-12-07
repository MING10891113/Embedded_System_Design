"""Step 1（PC / Colab）：訓練 float 模型 -> Float accuracy

輸出（out/）：
  float_model.h5      Keras 模型
  float_weights.npz   給 A9 基準用的 NumPy 權重
  float_model.tflite  TFLite 模型（備用）
  test_samples.npz    1000 張「已標準化」測試圖 + 標籤 + Keras 輸出 + mean/std
  norm.npz            標準化用的逐像素 mean/std（之後板上推論也要用）
用法： python 1_train_float.py            （預設 train+extra，最多 100 epochs）
      python 1_train_float.py --no-extra （只用 train 集，快很多）
"""
import argparse
import os

import numpy as np
import tensorflow as tf

from common import build_float_model, compile_and_train, get_datasets

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def export_npz(model, path):
    """Conv 層：存 W, b 與其後 BN 的 scale/shift（因 BN 在 MaxPool 之後，不能折進卷積）。
    Dense 層：BN 直接折進 W, b。"""
    arrays, idx, pending = {}, 0, None
    for layer in model.layers:
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
            w = layer.get_weights()[0]
            b = layer.get_weights()[1] if layer.use_bias else np.zeros(w.shape[-1], np.float32)
            kind = "conv" if isinstance(layer, tf.keras.layers.Conv2D) else "dense"
            pending = [idx, kind, w, b]
            arrays[f"W{idx}"], arrays[f"b{idx}"] = w, b
            idx += 1
        elif isinstance(layer, tf.keras.layers.BatchNormalization) and pending:
            i, kind, w, b = pending
            gamma, beta, mean, var = layer.get_weights()
            s = gamma / np.sqrt(var + layer.epsilon)
            t = beta - mean * s
            if kind == "conv":
                arrays[f"s{i}"], arrays[f"t{i}"] = s, t
            else:
                arrays[f"W{i}"], arrays[f"b{i}"] = w * s, b * s + t
            pending = None
    np.savez(path, **{k: v.astype(np.float32) for k, v in arrays.items()})
    print(f"Saved {idx} layers -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--no-extra", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tf.keras.utils.set_random_seed(0)

    train_ds, val_ds, test, mean, std = get_datasets(use_extra=not args.no_extra)
    np.savez(os.path.join(OUT, "norm.npz"), mean=mean, std=std)

    model = build_float_model()
    model.summary()
    acc = compile_and_train(model, train_ds, val_ds, test, args.epochs)
    print(f"\n>>> Float test accuracy: {acc * 100:.2f} %")

    model.save(os.path.join(OUT, "float_model.h5"))
    export_npz(model, os.path.join(OUT, "float_weights.npz"))
    with open(os.path.join(OUT, "float_model.tflite"), "wb") as f:
        f.write(tf.lite.TFLiteConverter.from_keras_model(model).convert())

    n = 1000
    x, y = test[0][:n], test[1][:n]
    probs = model.predict(x, batch_size=256, verbose=0)
    np.savez_compressed(os.path.join(OUT, "test_samples.npz"), x=x, y=y,
                        keras_probs=probs.astype(np.float32), mean=mean, std=std)
    print(f"Saved {n} test samples -> out/test_samples.npz")


if __name__ == "__main__":
    main()
