# 作業一：MNIST 手寫數字辨識 (MLP)

這個專案是國立暨南國際大學「機器學習」課程的第一次作業。目標是使用多層感知器 (Multi-Layer Perceptron, MLP) 模型對 MNIST 手寫數字資料集進行訓練，並透過一系列的實驗來比較不同參數設定下的模型表現。

## 檔案說明
- **`ML_HW1_018.pdf`**: 本次作業的詳細實驗報告。
- **`mnist_mlp_build_model.py`**: 用於建立、訓練並評估 MLP 模型的主要 Python 腳本。
- **`mnist.h5`**: 訓練後儲存的模型權重檔。
- **`mnist_mlp_predict.py`**: 展示如何載入模型並對新的圖片進行預測的腳本。
- **`test.jpg`**: 用於預測的範例手寫數字圖片。