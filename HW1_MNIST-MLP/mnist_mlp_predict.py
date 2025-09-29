# coding=utf-8

# 載入函示庫
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

num_classes = 10

# 模型架構
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(784,)))
model.add(Dense(512, activation='relu'))
model.add(Dense(512, activation='relu'))
model.add(Dense(num_classes, activation='softmax'))

# 載入模型
try:
    model.load_weights("mnist.h5")
    print("success")
except:
    print("error")
    
def plot_image(image):
    fig=plt.gcf()
    fig.set_size_inches(2, 2)
    plt.imshow(image,cmap='binary')
    plt.show()

# 讀取樣本
img=np.array(Image.open('test.jpg').convert('L'))
plot_image(img)

# 樣本前處理
x_Test = img.reshape(1,784).astype('float32')
x_Test_normalize = x_Test.astype('float32') / 255.0

# 樣本預測
prediction=model.predict(x_Test_normalize)
print(prediction[0])

classes_x=np.argmax(prediction,axis=1)
print(classes_x)

