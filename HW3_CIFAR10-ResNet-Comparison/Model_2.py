#=========== 第一步：數據處理 ===========#
label_dict = {
    'airplane': 0, 'automobile': 1, 'bird': 2, 'cat': 3, 'deer': 4,
    'dog': 5, 'frog': 6, 'horse': 7, 'ship': 8, 'truck': 9
}

import cv2
import os
import re
import random
import numpy as np
from keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import tensorflow as tf

print("Num GPUs Available: ", len(tf.config.list_physical_devices('GPU')))

label_data = open('trainLabels.csv', 'r').readlines()[1:]
x = []
y = []

for img_file in os.listdir('train'):
    if os.path.isfile(os.path.join('train', img_file)) and img_file.lower().endswith('.png'):
        img = cv2.imread(os.path.join('train', img_file))
        if img is None:
            print(f"Warning: Could not load {img_file}")
            continue
        image_id_str = re.split('[.]', img_file)[0]
        try:
            image_id = int(image_id_str)
            csv_index = image_id - 1
            if csv_index < 0 or csv_index >= len(label_data):
                print(f"Warning: Image ID {image_id} out of CSV range")
                continue
            label = label_data[csv_index].replace('\n', '').split(',')[1]
            x.append(img)
            y.append(label_dict[label])
        except ValueError:
            print(f"Warning: Skipping {img_file} - invalid ID")
            continue

if not x:
    raise ValueError("No valid training images loaded.")
print(f"Loaded {len(x)} training images.")

xy = list(zip(x, y))
random.shuffle(xy)
x, y = zip(*xy)

x = np.array(x) / 255.0
y = to_categorical(np.array(y), num_classes=10)

x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.2, random_state=42)

#=========== 第二步：模型構建 ===========#
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, Dense, Dropout, Flatten, BatchNormalization, Add, Activation
from keras.regularizers import l2

def residual_block(x, filters, kernel_size=(3, 3)):
    conv1 = Conv2D(filters, kernel_size, activation='relu', padding='same')(x)
    conv1 = BatchNormalization()(conv1)
    conv2 = Conv2D(filters, kernel_size, padding='same')(conv1)
    conv2 = BatchNormalization()(conv2)
    out = Add()([x, conv2])
    out = Activation('relu')(out)
    return out

inputs = Input(shape=(32, 32, 3))
x = Conv2D(64, (3, 3), activation='relu', padding='same')(inputs)
x = BatchNormalization()(x)
x = residual_block(x, 64)
x = residual_block(x, 64)
x = MaxPooling2D(pool_size=(2, 2))(x)
x = Dropout(0.25)(x)

x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = residual_block(x, 128)
x = residual_block(x, 128)
x = MaxPooling2D(pool_size=(2, 2))(x)
x = Dropout(0.3)(x)

x = Conv2D(256, (3, 3), activation='relu', padding='same')(x)
x = BatchNormalization()(x)
x = residual_block(x, 256)
x = residual_block(x, 256)
x = MaxPooling2D(pool_size=(2, 2))(x)
x = Dropout(0.35)(x)

x = Flatten()(x)
x = Dense(1024, activation='relu', kernel_regularizer=l2(0.005))(x)
x = Dropout(0.4)(x)
outputs = Dense(10, activation='softmax')(x)

model = Model(inputs, outputs)
print(model.summary())

#=========== 第三步：編譯模型 ===========#
from keras.optimizers import Adam
from keras.losses import CategoricalCrossentropy

model.compile(
    loss=CategoricalCrossentropy(label_smoothing=0.05),
    optimizer=Adam(learning_rate=0.01),  # 降低初始學習率
    metrics=['accuracy']
)

#=========== 第四步：訓練模型 ===========#
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import EarlyStopping, ReduceLROnPlateau

def cutout(img):
    h, w = img.shape[0], img.shape[1]
    mask_size = np.random.randint(4, 12)
    y = np.random.randint(h)
    x = np.random.randint(w)
    y1 = np.clip(y - mask_size // 2, 0, h)
    y2 = np.clip(y + mask_size // 2, 0, h)
    x1 = np.clip(x - mask_size // 2, 0, w)
    x2 = np.clip(x + mask_size // 2, 0, w)
    img[y1:y2, x1:x2, :] = 0
    return img

datagen = ImageDataGenerator(
    rotation_range=25,  # 減弱增強
    width_shift_range=0.25,
    height_shift_range=0.25,
    zoom_range=0.25,
    horizontal_flip=True,
    preprocessing_function=cutout
)
datagen.fit(x_train)

early_stopping = EarlyStopping(monitor='val_accuracy', patience=30 ,restore_best_weights=True, mode='max')
lr_reducer = ReduceLROnPlateau(monitor='val_loss', factor=0.1, patience=5, min_lr=1e-6, verbose=1)

history = model.fit(
    datagen.flow(x_train, y_train, batch_size=256),
    validation_data=(x_val, y_val),
    epochs=300,
    steps_per_epoch=len(x_train) // 256,
    callbacks=[early_stopping, lr_reducer],
    verbose=1
)

#=========== 第五步：可視化訓練歷史 ===========#
import matplotlib.pyplot as plt

def show_train_history(train_history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    
    ax1.plot(train_history.history['accuracy'], label='Train')
    ax1.plot(train_history.history['val_accuracy'], label='Validation')
    ax1.set_title('Model Accuracy')
    ax1.set_ylabel('Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.legend(loc='upper left')
    
    ax2.plot(train_history.history['loss'], label='Train')
    ax2.plot(train_history.history['val_loss'], label='Validation')
    ax2.set_title('Model Loss')
    ax2.set_ylabel('Loss')
    ax2.set_xlabel('Epoch')
    ax2.legend(loc='upper left')
    
    plt.show()

show_train_history(history)

#=========== 提交 ===========#
label_dict_reverse = {label_dict[i]: i for i in label_dict}
result_dict = dict()

test_files = sorted(os.listdir('test'))
total_files = len(test_files)
print(f"Found {total_files} files in 'test' folder: {test_files[:5]}")

batch_size = 256
processed_files = set()
checkpoint_interval = 50000

for start_idx in range(0, total_files, batch_size):
    end_idx = min(start_idx + batch_size, total_files)
    batch_files = test_files[start_idx:end_idx]
    batch_images = []
    batch_ids = []

    for img_file in batch_files:
        if img_file in processed_files:
            print(f"Skipping duplicate file: {img_file}")
            continue
        if os.path.isfile(os.path.join('test', img_file)) and img_file.lower().endswith('.png'):
            img = cv2.imread('test/' + img_file)
            if img is None:
                print(f"Warning: Could not load {img_file}")
                continue
            try:
                image_id = int(re.split('[.]', img_file)[0])
                batch_images.append(img / 255.0)
                batch_ids.append(image_id)
                processed_files.add(img_file)
            except ValueError:
                print(f"Warning: Skipping {img_file} - invalid ID")
                continue

    if batch_images:
        batch_array = np.array(batch_images)
        preds = np.argmax(model.predict(batch_array, verbose=0), axis=1)
        for image_id, pred in zip(batch_ids, preds):
            result_dict[image_id] = label_dict_reverse[pred]
            print(f"[{len(processed_files)}/{total_files}] Predicted {image_id}.png: {label_dict_reverse[pred]}")
        del batch_array, batch_images, batch_ids

    if len(processed_files) % checkpoint_interval == 0 and len(processed_files) > 0:
        temp_csv = 'id,label\n'
        for i in range(1, max(result_dict.keys()) + 1):
            try:
                temp_csv += str(i) + ',' + result_dict[i] + '\n'
            except KeyError:
                temp_csv += str(i) + ',unknown\n'
        with open('submit_temp2.csv', 'w') as f:
            f.write(temp_csv)
        print(f"Saved checkpoint at {len(processed_files)} images.")

if result_dict:
    result_csv = 'id,label\n'
    for i in range(1, max(result_dict.keys()) + 1):
        try:
            result_csv += str(i) + ',' + result_dict[i] + '\n'
        except KeyError:
            print(f"Warning: Missing prediction for ID {i}. Filling with 'unknown'")
            result_csv += str(i) + ',unknown\n'

    open('submit2.csv', 'w').write(result_csv)
    print("Submission file 'submit2.csv' generated.")
    with open('submit2.csv', 'r') as f:
        print("Sample of 'submit1.csv':")
        print(''.join(f.readlines()[:5]))
else:
    raise ValueError("No valid test images processed. Check 'test' folder.")