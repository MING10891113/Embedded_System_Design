# D4 Week 1 — SVHN CNN（hls4ml 論文）

## 環境（PC / WSL2，Python 3.10 或 3.11）

    pip install "tensorflow==2.14.*" "qkeras==0.9.0" "numpy<2" scipy pyparsing tensorflow-model-optimization

## 步驟

| 步驟 | 在哪裡跑 | 指令 | 填到報告的欄位 |
|---|---|---|---|
| 1 | PC | `python 1_train_float.py --epochs 50` | Float accuracy |
| 2 | PC | `python 2_train_qat.py --bits 7 --epochs 50` | Quantized (QAT) accuracy |
| 3 | PYNQ-Z2 | `python3 3_a9_baseline.py --runs 200` | A9 inference time |

第一次執行會自動下載 SVHN（約 180 MB 放到 `data/`）。

### 步驟 3：複製到板子

    scp out/float_weights.npz out/test_samples.npz out/float_model.tflite 3_a9_baseline.py xilinx@<板子IP>:~/d4/

板子上只需要 NumPy。若想多量 TFLite，可試 `pip3 install tflite-runtime`，裝得起來再加 `--tflite`；
裝不起來就在問題欄寫原因，以 NumPy 版當 baseline。

腳本會先印出 `max |numpy - keras|`，要小於 1e-4 才表示 A9 上的實作正確。

## 輸出檔
- `out/float_model.h5`, `out/qkeras_7bit.h5`（Week 2 給 hls4ml 用）
- `out/float_weights.npz`（BN 已折疊）、`out/test_samples.npz`、`out/float_model.tflite`

## 注意
- 論文模型還有剪枝（pruning），Week 1 先不做；7-bit QAT 若明顯低於 float，可把 epochs 拉高或把 `lr` 調小。
- 準確率會隨隨機種子有 ±0.5% 左右的變動，報告上寫實際量到的數字。
