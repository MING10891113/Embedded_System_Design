"""共用：SVHN 載入 + 模型定義（依 arXiv:2101.05108 的設定）

論文設定：
- 資料：train + extra（約 60 萬張），切 10% 當驗證集
- 前處理：/255 後，用訓練集算「逐像素」平均與標準差做標準化
- 架構：3 x [Conv3x3(無 bias) -> MaxPool2x2 -> BN -> ReLU]（16,16,24）
        -> Dense42 -> BN -> ReLU -> Dense64 -> BN -> ReLU -> Dense10 -> softmax
- 訓練：Adam lr=0.003、batch 1024、最多 100 epochs；
        val_loss 5 epochs 沒進步 -> lr x0.1（最低 1e-6）；10 epochs 沒進步 -> 停止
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
BATCH = 1024


def _load_split(split):
    os.makedirs(DATA_DIR, exist_ok=True)
    path = os.path.join(DATA_DIR, f"{split}_32x32.mat")
    if not os.path.exists(path):
        print(f"Downloading {split} set ...", flush=True)
        urllib.request.urlretrieve(SVHN_URL.format(split), path)
    m = scipy.io.loadmat(path)
    x = np.ascontiguousarray(np.transpose(m["X"], (3, 0, 1, 2)))  # uint8 (N,32,32,3)
    y = m["y"].flatten().astype(np.int64)
    y[y == 10] = 0
    return x, y


def load_svhn(use_extra=True):
    """回傳 uint8 影像（省記憶體），標準化在 get_datasets 裡做。"""
    xs, ys = zip(*[_load_split(s) for s in (["train", "extra"] if use_extra else ["train"])])
    x_test, y_test = _load_split("test")
    return (np.concatenate(xs), np.concatenate(ys)), (x_test, y_test)


def pixel_stats(x_u8, chunk=50000):
    """逐像素平均/標準差（在 /255 之後的尺度），分批算避免爆記憶體。"""
    s = np.zeros(x_u8.shape[1:], np.float64)
    s2 = np.zeros(x_u8.shape[1:], np.float64)
    for i in range(0, len(x_u8), chunk):
        c = x_u8[i:i + chunk].astype(np.float64) / 255.0
        s += c.sum(0)
        s2 += (c ** 2).sum(0)
    mean = s / len(x_u8)
    std = np.sqrt(np.maximum(s2 / len(x_u8) - mean ** 2, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


def standardize(x_u8, mean, std):
    return (x_u8.astype(np.float32) / 255.0 - mean) / std


def get_datasets(use_extra=True, seed=0):
    """回傳 train_ds, val_ds (tf.data), (x_test, y_test)（已標準化）, mean, std"""
    import tensorflow as tf

    (x, y), (x_test, y_test) = load_svhn(use_extra)
    idx = np.random.default_rng(seed).permutation(len(x))
    n_val = len(x) // 10
    val_idx, tr_idx = np.sort(idx[:n_val]), idx[n_val:]
    x_val, y_val = x[val_idx], y[val_idx]
    x_tr, y_tr = x[tr_idx], y[tr_idx]
    del x, y
    print(f"train {len(x_tr)}  val {len(x_val)}  test {len(x_test)}", flush=True)

    mean, std = pixel_stats(x_tr)
    m_t, s_t = tf.constant(mean), tf.constant(std)

    def prep(xb, yb):
        return (tf.cast(xb, tf.float32) / 255.0 - m_t) / s_t, yb

    def make(xa, ya, shuffle):
        ds = tf.data.Dataset.from_tensor_slices((xa, ya))
        if shuffle:
            ds = ds.shuffle(100_000, seed=seed, reshuffle_each_iteration=True)
        return ds.batch(BATCH).map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(2)

    return (make(x_tr, y_tr, True), make(x_val, y_val, False),
            (standardize(x_test, mean, std), y_test), mean, std)


def build_float_model():
    from tensorflow.keras import layers, models

    inp = layers.Input((32, 32, 3), name="input")
    x = inp
    for i, f in enumerate(FILTERS):
        x = layers.Conv2D(f, 3, use_bias=False, name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.BatchNormalization(name=f"bn_conv{i}")(x)
        x = layers.Activation("relu", name=f"relu_conv{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    for i, d in enumerate(DENSE):
        x = layers.Dense(d, use_bias=False, name=f"dense{i}")(x)
        x = layers.BatchNormalization(name=f"bn_dense{i}")(x)
        x = layers.Activation("relu", name=f"relu_dense{i}")(x)
    x = layers.Dense(N_CLASSES, name="output_dense")(x)
    out = layers.Activation("softmax", name="output_softmax")(x)
    return models.Model(inp, out, name="svhn_float")


def build_qkeras_model(bits=7, int_bits=0):
    from tensorflow.keras import layers, models
    from qkeras import QActivation, QConv2D, QDense, quantized_bits, quantized_relu

    wq = quantized_bits(bits, int_bits, alpha=1)
    inp = layers.Input((32, 32, 3), name="input")
    x = inp
    for i, f in enumerate(FILTERS):
        x = QConv2D(f, 3, use_bias=False, kernel_quantizer=wq, name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"pool{i}")(x)
        x = layers.BatchNormalization(name=f"bn_conv{i}")(x)
        x = QActivation(quantized_relu(bits), name=f"relu_conv{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    for i, d in enumerate(DENSE):
        x = QDense(d, use_bias=False, kernel_quantizer=wq, name=f"dense{i}")(x)
        x = layers.BatchNormalization(name=f"bn_dense{i}")(x)
        x = QActivation(quantized_relu(bits), name=f"relu_dense{i}")(x)
    x = QDense(N_CLASSES, kernel_quantizer=wq, bias_quantizer=wq, name="output_dense")(x)
    out = layers.Activation("softmax", name="output_softmax")(x)
    return models.Model(inp, out, name=f"svhn_qkeras_{bits}bit")


def compile_and_train(model, train_ds, val_ds, test, epochs=100, lr=3e-3):
    import tensorflow as tf

    model.compile(optimizer=tf.keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.1, patience=5,
                                             min_lr=1e-6, verbose=1),
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                         restore_best_weights=True, verbose=1),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=cbs, verbose=2)
    _, acc = model.evaluate(*test, batch_size=BATCH, verbose=0)
    return acc
