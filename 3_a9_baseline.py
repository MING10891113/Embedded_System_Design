"""Step 3（在 PYNQ-Z2 的 ARM Cortex-A9 上跑）：A9 軟體基準 -> A9 inference time

只需要 NumPy（PYNQ image 內建），不需要 TensorFlow。
把 out/float_weights.npz 和 out/test_samples.npz 複製到板子上同一個資料夾。

用法（板子上）：
  python3 3_a9_baseline.py                 # NumPy 版
  python3 3_a9_baseline.py --tflite        # 若有裝 tflite-runtime，再量一次 TFLite 版
計時方式：batch size 1、先熱身 10 次、再對 N 次推論取平均。
"""
import argparse
import platform
import time

import numpy as np


def conv3x3_valid(x, w, b):
    """x: (H,W,C), w: (3,3,C,F) -> (H-2, W-2, F)；im2col + 矩陣乘法。"""
    H, W, C = x.shape
    kh, kw, _, F = w.shape
    oh, ow = H - kh + 1, W - kw + 1
    s = x.strides
    cols = np.lib.stride_tricks.as_strided(
        x, shape=(oh, ow, kh, kw, C), strides=(s[0], s[1], s[0], s[1], s[2]))
    return cols.reshape(oh * ow, kh * kw * C) @ w.reshape(-1, F) + b


def maxpool2(x):
    H, W, C = x.shape
    H2, W2 = H // 2, W // 2
    return x[:H2 * 2, :W2 * 2].reshape(H2, 2, W2, 2, C).max(axis=(1, 3))


class NumpyCNN:
    def __init__(self, npz_path):
        d = np.load(npz_path)
        n = len([k for k in d.files if k.startswith("W")])
        self.W = [d[f"W{i}"] for i in range(n)]
        self.b = [d[f"b{i}"] for i in range(n)]
        self.s = [d[f"s{i}"] for i in range(3)]  # conv 後 BN 的 scale/shift
        self.t = [d[f"t{i}"] for i in range(3)]

    def __call__(self, img):  # img: (32,32,3) float32，已標準化
        x = img
        for i in range(3):  # Conv -> MaxPool -> BN -> ReLU
            oh, ow = x.shape[0] - 2, x.shape[1] - 2
            x = conv3x3_valid(x, self.W[i], self.b[i]).reshape(oh, ow, -1)
            x = np.maximum(maxpool2(x) * self.s[i] + self.t[i], 0)
        x = x.reshape(-1)
        for i in range(3, len(self.W) - 1):
            x = np.maximum(x @ self.W[i] + self.b[i], 0)
        z = x @ self.W[-1] + self.b[-1]
        e = np.exp(z - z.max())
        return e / e.sum()


def make_tflite():
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # PC 上測試用
    itp = Interpreter(model_path="float_model.tflite", num_threads=1)
    itp.allocate_tensors()
    inp = itp.get_input_details()[0]["index"]
    out = itp.get_output_details()[0]["index"]

    def run(img):
        itp.set_tensor(inp, img[None])
        itp.invoke()
        return itp.get_tensor(out)[0]
    return run


def benchmark(name, fn, x, y, n_runs, warmup=10):
    for i in range(warmup):
        fn(x[i % len(x)])
    times = []
    for i in range(n_runs):
        img = x[i % len(x)]
        t0 = time.perf_counter()
        fn(img)
        times.append(time.perf_counter() - t0)
    times = np.array(times) * 1e3
    preds = np.array([fn(img).argmax() for img in x])
    acc = (preds == y).mean() * 100
    print(f"\n[{name}]")
    print(f"  latency  mean {times.mean():.3f} ms | median {np.median(times):.3f} ms | "
          f"std {times.std():.3f} ms  (warmup {warmup}, runs {n_runs}, batch 1, input 32x32x3)")
    print(f"  throughput {1000 / times.mean():.1f} frames/s")
    print(f"  accuracy on {len(x)} test images: {acc:.2f} %")
    return times.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--tflite", action="store_true")
    args = ap.parse_args()

    print("machine:", platform.machine(), "| python", platform.python_version(),
          "| numpy", np.__version__)
    d = np.load("test_samples.npz")
    x, y = d["x"].astype(np.float32), d["y"]

    model = NumpyCNN("float_weights.npz")
    # 先確認 NumPy 實作和 Keras 結果一致
    diff = max(np.abs(model(x[i]) - d["keras_probs"][i]).max() for i in range(20))
    print(f"max |numpy - keras| on 20 images: {diff:.2e}  (應 < 1e-4)")

    benchmark("NumPy float32", model, x, y, args.runs)
    if args.tflite:
        benchmark("TFLite float32, 1 thread", make_tflite(), x, y, args.runs)


if __name__ == "__main__":
    main()
