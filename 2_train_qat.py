"""Step 2（在 PC 上跑）：QKeras 7-bit 量化感知訓練 -> Quantized (QAT) accuracy

輸出：out/qkeras_7bit.h5（Week 2 給 hls4ml 轉換用）
用法： python 2_train_qat.py --bits 7 --epochs 50
"""
import argparse
import os

import tensorflow as tf

from common import build_qkeras_model, compile_and_train, load_svhn

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=50)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    tf.keras.utils.set_random_seed(0)

    train, test = load_svhn()
    model = build_qkeras_model(bits=args.bits)
    model.summary()
    acc = compile_and_train(model, train, test, args.epochs)
    print(f"\n>>> QAT {args.bits}-bit test accuracy: {acc * 100:.2f} %")

    path = os.path.join(OUT, f"qkeras_{args.bits}bit.h5")
    model.save(path)
    print("Saved", path)


if __name__ == "__main__":
    main()
