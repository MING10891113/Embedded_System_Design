# D4 Week 1 — SVHN CNN with hls4ml (Aarrestad et al., MLST 2021)

## Files
| File | Runs on | Purpose |
|---|---|---|
| `common.py` | PC / Colab | SVHN loading (train + extra), per-pixel standardization, float and QKeras models, paper training setup |
| `1_train_float.py` | PC / Colab | Train the float model -> Float accuracy; export weights for the A9 |
| `2_train_qat.py` | PC / Colab | 7-bit QKeras quantization-aware training -> QAT accuracy; `qkeras_7bit.h5` for hls4ml |
| `3_a9_baseline.py` | PYNQ-Z2 (ARM A9) | NumPy inference baseline: 10 warm-up runs, mean over 200 inferences, batch 1 |
| `D4_Week1_v2_Colab.ipynb` | Colab | All of the above as one notebook |

## Environment (PC / Colab)
Python 3.10 (TensorFlow 2.14 GPU needs TensorRT 8.5, which has no Python 3.11 wheels):

    pip install "tensorflow[and-cuda]==2.14.*" "qkeras==0.9.0" "numpy<2" scipy pyparsing tensorflow-model-optimization

## Run
    python 1_train_float.py              # train + extra (paper setup); add --no-extra for train set only
    python 2_train_qat.py --bits 7

Copy `3_a9_baseline.py`, `out/float_weights.npz`, `out/test_samples.npz` to the board:

    cd /home/xilinx/jupyter_notebooks
    python3 3_a9_baseline.py --runs 200

## Week 1 results
| Metric | Value | Paper |
|---|---|---|
| Float accuracy | 94.11 % | about 94 % |
| QAT accuracy (7-bit) | 94.03 % | about 94 % (Q / QP 7-bit) |
| A9 inference time (NumPy 1.13.3, Python 3.6.5) | 7.612 ms (131.4 frames/s) | — |

Train set only (`--no-extra`): float 89.74 %. The NumPy implementation matches Keras (max difference 2.4e-7).
