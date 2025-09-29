import numpy as np
import pandas as pd
from keras.models import Sequential
from keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from keras.optimizers import Adam
from keras.utils import to_categorical
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# 讀取train data
train_data = pd.read_csv('train.csv')  # EXCEL檔案路徑
x = train_data.drop('label', axis=1).values / 255.0  # 正規化[0, 1]
y = to_categorical(train_data['label'].values, num_classes=10)  # one-hot encoding

# data reshape 為 (樣本數, 高度, 寬度, 通道數)配合CNN輸入格式
x = x.reshape(-1, 28, 28, 1)  # (42000, 28, 28, 1)

print("Training data shape:", x.shape)  # (42000, 28, 28, 1)
print("Label shape:", y.shape)  # (42000, 10)

# 手動分割訓練集和驗證集
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)

# data增強（train data）
train_datagen = ImageDataGenerator(
rotation_range=20, # random 旋轉 ±20 度
    width_shift_range=0.15,  # 水平平移 ±15%
    height_shift_range=0.15,  # 垂直平移 ±15%
    zoom_range=0.15,  # 隨機縮放 ±15%
    shear_range=0.15,  # 剪切變換
    fill_mode='nearest'
)

# val data在沒有增強數據下，也能確保data輸入格式相符
val_datagen = ImageDataGenerator()

# 建train和val的generator
train_generator = train_datagen.flow(x_train, y_train, batch_size=128)
val_generator = val_datagen.flow(x_val, y_val, batch_size=128)

# 建CNN model
model = Sequential([
    # 第一個卷積層 + 池化層
    Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1), padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # 第二個卷積層 + 池化層
    Conv2D(64, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # 第三個卷積層 + 池化層
    Conv2D(128, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    MaxPooling2D((2, 2)),
    Dropout(0.2),

    # 第四個卷積層
    Conv2D(256, (3, 3), activation='relu', padding='same'),
    BatchNormalization(),
    Dropout(0.2),

    # 展平並加入全連接層
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(10, activation='softmax')  # 輸出層
])

# 顯示模型結構
model.summary()
model.compile(loss='categorical_crossentropy',
              optimizer=Adam(learning_rate=0.01),
              metrics=['accuracy'])
#early stopping and learning rate
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-10)

# 訓練模型
batch_size = 256
epochs = 100

history = model.fit(train_generator,
                    epochs=epochs,
                    validation_data=val_generator,
                    callbacks=[early_stopping, reduce_lr],
                    verbose=1)


# 顯示訓練過程的準確率與損失圖表
def show_train_history(train_history):
    # 準確率圖
    plt.plot(train_history.history['accuracy'])
    plt.plot(train_history.history['val_accuracy'])
    plt.title('Train History - Accuracy')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.show()

    # 損失圖
    plt.plot(train_history.history['loss'])
    plt.plot(train_history.history['val_loss'])
    plt.title('Train History - Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['Train', 'Validation'], loc='upper left')
    plt.show()


show_train_history(history)

# 儲存模型權重
try:
    model.save_weights("mnist_cnn_improved.h5")
    print("Weights saved successfully to mnist_cnn_improved.h5")
except:
    print("Error saving weights")

# 讀取測試數據並預測
test_data = pd.read_csv('test.csv')  # EXCEL檔案路徑
x_test = test_data.values / 255.0  # 正規化測試數據
x_test = x_test.reshape(-1, 28, 28, 1)  #  CNN 輸入格式
predictions = np.argmax(model.predict(x_test, verbose=0), axis=1)  # 預測並取最大值

# 生成提交檔案
submission = pd.DataFrame({'ImageId': np.arange(1, len(predictions) + 1), 'Label': predictions})
submission.to_csv('submit_cnn_improved.csv', index=False)
print("Submission file 'submit_cnn_improved.csv' created successfully")
