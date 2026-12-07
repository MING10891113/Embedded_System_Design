"""Step 1（在 PC 上跑）：訓練 float 模型 -> Float accuracy

輸出（放在 out/）：
  float_model.h5        Keras 模型
  float_weights.npz     BN 已折疊進權重的 NumPy 權重（給 A9 基準用）
  float_model.tflite    TFLite 模型（A9 若裝得了 tflite-runtime 可用）
  test_samples.npz      1000 張測試圖 + 標籤（複製到板子上）
用法： python 1_train_float.py --epochs 50
"""
import argparse
import os

import numpy as np
import tensorflow as tf

from common import build_float_model, compile_and_train, load_svhn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def fold_bn_to_npz(model, path):
    """把每個 Conv/Dense + 後面的 BN 折成 (W, b)，存成 npz。"""
    arrays = {}
    layers = model.layers
    idx = 0
    for i, layer in enumerate(layers):
        if not isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
            continue
        w = layer.get_weights()[0]
        b = layer.get_weights()[1] if layer.use_bias else np.zeros(w.shape[-1], np.float32)
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        if isinstance(nxt, tf.keras.layers.BatchNormalization):
            gamma, beta, mean, var = nxt.get_weights()
            scale = gamma / np.sqrt(var + nxt.epsilon)
            w = w * scale  # 最後一軸是輸出通道
            b = (b - mean) * scale + beta
        arrays[f"W{idx}"] = w.astype(np.float32)
        arrays[f"b{idx}"] = b.astype(np.float32)
        idx += 1
    np.savez(path, **arrays)
    print(f"Saved {idx} folded layers -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tf.keras.utils.set_random_seed(0)

    train, test = load_svhn()
    print("train", train[0].shape, "test", test[0].shape)

    model = build_float_model()
    model.summary()
    acc = compile_and_train(model, train, test, args.epochs)
    print(f"\n>>> Float test accuracy: {acc * 100:.2f} %")

    model.save(os.path.join(OUT, "float_model.h5"))
    fold_bn_to_npz(model, os.path.join(OUT, "float_weights.npz"))

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    with open(os.path.join(OUT, "float_model.tflite"), "wb") as f:
        f.write(conv.convert())

    n = 1000
    probs = model.predict(test[0][:n], batch_size=256, verbose=0)
    np.savez_compressed(os.path.join(OUT, "test_samples.npz"),
                        x=test[0][:n], y=test[1][:n], keras_probs=probs.astype(np.float32))
    print(f"Saved {n} test samples (with Keras outputs for checking) -> out/test_samples.npz")


if __name__ == "__main__":
    main()
