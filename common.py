"""共用：SVHN 載入 + 模型定義（依 arXiv:2101.05108 的 SVHN CNN 架構）

架構：3 x [Conv3x3 -> BN -> ReLU -> MaxPool2x2]（16, 16, 24 filters）
      -> Dense 42 -> BN -> ReLU -> Dense 64 -> BN -> ReLU -> Dense 10 softmax
輸入 32x32x3，像素縮放到 [0, 1]。
"""
import os
import urllib.request

import numpy as np
import scipy.io

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SVHN_URL = "http://ufldl.stanford.edu/housenumbers/{}_32x32.mat"

FILTERS = [16, 16, 24]
DENSE = [42, 64]
N_CLASSES = 10


def load_svhn():
    """回傳 (x_train, y_train), (x_test, y_test)；x 為 float32 NHWC [0,1]，y 為 0..9 整數。"""
    os.makedirs(DATA_DIR, exist_ok=True)
    out = []
    for split in ("train", "test"):
        path = os.path.join(DATA_DIR, f"{split}_32x32.mat")
        if not os.path.exists(path):
            print(f"Downloading {split} set ...")
            urllib.request.urlretrieve(SVHN_URL.format(split), path)
        m = scipy.io.loadmat(path)
        x = np.transpose(m["X"], (3, 0, 1, 2)).astype(np.float32) / 255.0  # (N,32,32,3)
        y = m["y"].flatten().astype(np.int64)
        y[y == 10] = 0  # SVHN 把數字 0 標成 10
        out.append((x, y))
    return out[0], out[1]


def build_float_model():
    from tensorflow.keras import layers, models

    inp = layers.Input((32, 32, 3), name="input")
    x = inp
    for i, f in enumerate(FILTERS):
        x = layers.Conv2D(f, 3, use_bias=False, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn_conv{i}")(x)
        x = layers.Activation("relu", name=f"relu_conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    for i, d in enumerate(DENSE):
        x = layers.Dense(d, use_bias=False, name=f"dense{i}")(x)
        x = layers.BatchNormalization(name=f"bn_dense{i}")(x)
        x = layers.Activation("relu", name=f"relu_dense{i}")(x)
    x = layers.Dense(N_CLASSES, name="output_dense")(x)
    out = layers.Activation("softmax", name="output_softmax")(x)
    return models.Model(inp, out, name="svhn_float")


def build_qkeras_model(bits=7, int_bits=0):
    """QKeras 量化感知訓練版本（論文 QP 7-bit 對應 bits=7）。"""
    from tensorflow.keras import layers, models
    from qkeras import QActivation, QConv2D, QDense, quantized_bits, quantized_relu

    wq = quantized_bits(bits, int_bits, alpha=1)
    inp = layers.Input((32, 32, 3), name="input")
    x = inp
    for i, f in enumerate(FILTERS):
        x = QConv2D(f, 3, use_bias=False, kernel_quantizer=wq, name=f"conv{i}")(x)
        x = layers.BatchNormalization(name=f"bn_conv{i}")(x)
        x = QActivation(quantized_relu(bits), name=f"relu_conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    for i, d in enumerate(DENSE):
        x = QDense(d, use_bias=False, kernel_quantizer=wq, name=f"dense{i}")(x)
        x = layers.BatchNormalization(name=f"bn_dense{i}")(x)
        x = QActivation(quantized_relu(bits), name=f"relu_dense{i}")(x)
    x = QDense(N_CLASSES, kernel_quantizer=wq, bias_quantizer=wq, name="output_dense")(x)
    out = layers.Activation("softmax", name="output_softmax")(x)
    return models.Model(inp, out, name=f"svhn_qkeras_{bits}bit")


def compile_and_train(model, train, test, epochs, batch_size=1024, lr=3e-3):
    import tensorflow as tf

    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cbs = [
        tf.keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, verbose=1),
        tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True, verbose=1),
    ]
    model.fit(*train, validation_split=0.1, epochs=epochs, batch_size=batch_size,
              callbacks=cbs, verbose=2)
    _, acc = model.evaluate(*test, batch_size=1024, verbose=0)
    return acc
