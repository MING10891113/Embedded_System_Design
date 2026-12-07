"""Step 2（PC / Colab）：QKeras 7-bit 量化感知訓練 -> Quantized (QAT) accuracy

輸出：out/qkeras_7bit.h5（Week 2 給 hls4ml 轉換用）、out/norm.npz
用法： python 2_train_qat.py --bits 7            （預設 train+extra）
      python 2_train_qat.py --bits 7 --no-extra
"""
import argparse
import os

import numpy as np
import tensorflow as tf

from common import build_qkeras_model, compile_and_train, get_datasets

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--no-extra", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tf.keras.utils.set_random_seed(0)

    train_ds, val_ds, test, mean, std = get_datasets(use_extra=not args.no_extra)
    np.savez(os.path.join(OUT, "norm.npz"), mean=mean, std=std)

    model = build_qkeras_model(bits=args.bits)
    model.summary()
    acc = compile_and_train(model, train_ds, val_ds, test, args.epochs)
    print(f"\n>>> QAT {args.bits}-bit test accuracy: {acc * 100:.2f} %")

    path = os.path.join(OUT, f"qkeras_{args.bits}bit.h5")
    model.save(path)
    print("Saved", path)


if __name__ == "__main__":
    main()
