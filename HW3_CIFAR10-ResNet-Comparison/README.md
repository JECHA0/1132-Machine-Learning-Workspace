# 作業三：CIFAR-10 影像分類 (模型比較與優化)

本專案挑戰更複雜的 CIFAR-10 資料集，核心在於設計、訓練並比較兩種客製化的深度卷積神經網路 (`Model 1` 與 `Model 2`)。

## Kaggle 競賽成績
本專案的最佳模型 (`Model 2`) 在 Kaggle 的 [CIFAR-10](https://www.kaggle.com/c/cifar-10) 競賽中取得了 **86.51%** 的準確率。
![Kaggle Score](ML_HW3.png)

## 模型架構比較
- **Model 1 (ResNet-like)**: 採用了**殘差區塊 (Residual Blocks)**，並在預測時使用**測試時增強 (TTA)**。
- **Model 2 (最佳模型)**: 採用深度 CNN 架構，並透過**高強度的資料增強**與**較高的 Dropout 率**進行強力正規化。