# coding=utf-8

# 載入函示庫
from tensorflow import keras
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import RMSprop
from sklearn.metrics import classification_report

batch_size = 1024
num_classes = 10
epochs = 20

# 下載mnist範例資料檔分兩部分：訓練資料集x_train, y_train(標記)和測試資料集x_test,y_test
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# 資料格式化和正規化
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)
x_train = x_train.astype('float32')
x_test = x_test.astype('float32')
x_train /= 255
x_test /= 255
print(x_train.shape[0], 'train samples')
print(x_test.shape[0], 'test samples')

print(type(y_train))
print(y_train.shape)
print(y_train[:5])

# 類別轉換成onehot encoding
y_train = keras.utils.to_categorical(y_train, num_classes)
y_test = keras.utils.to_categorical(y_test, num_classes)

# 模型架構
model = Sequential()
# 輸入層
model.add(Dense(512, activation='relu', input_shape=(784,)))
# 隱藏層
model.add(Dense(512, activation='relu'))
# 隱藏層
model.add(Dense(512, activation='relu'))
# 輸出層
model.add(Dense(num_classes, activation='softmax'))
# 模型架構摘要
model.summary()

# 模型訓練
model.compile(loss='categorical_crossentropy',
              optimizer=RMSprop(),
              metrics=['acc'])

train_history = model.fit(x_train, y_train,
                    batch_size=batch_size,
                    epochs=epochs,
                    verbose=1,
                    validation_split=0.2)

# 模型評估
y_pred = model.predict(x_test)
y_pred_class = y_pred.argmax(axis=1)
y_test_class = y_test.argmax(axis=1)
report = classification_report(y_test_class, y_pred_class, digits=2)
print(report)

# score = model.evaluate(x_test, y_test, verbose=0)
# print('Test loss:', score[0])
# print('Test accuracy:', score[1])

import matplotlib.pyplot as plt
def show_train_history(train_type,test_type):
    plt.plot(train_history.history[train_type])
    plt.plot(train_history.history[test_type])
    plt.title('Train History')
    if train_type == 'acc':
        plt.ylabel('Accuracy')
    else:
        plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(['train', 'test'], loc='upper left')
    plt.show()

show_train_history('acc','val_acc')
show_train_history('loss','val_loss')



# 儲存模型
try:
    model.save_weights("mnist.h5")
    print("success")
except:
    print("error")
