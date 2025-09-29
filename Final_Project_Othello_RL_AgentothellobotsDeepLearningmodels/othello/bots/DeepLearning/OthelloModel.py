from keras.models import Model
from keras.layers import (
    Input,
    Reshape,
    GlobalAveragePooling2D,
    Dense,
    Conv2D,
    BatchNormalization,
    Activation,
    add,
    Dropout,
    multiply
)
from keras.optimizers import Adam
from keras.regularizers import l2
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.metrics import CategoricalAccuracy
import numpy as np
import os
import time

class OthelloModel:
    def __init__(self, input_shape=(6,6)):
        self.input_boards = Input(shape=input_shape)
        x_image = Reshape(input_shape + (1,))(self.input_boards)
        resnet_v12 = self.resnet_v1(inputs=x_image, num_res_blocks=2)
        gap1 = GlobalAveragePooling2D()(resnet_v12)
        self.pi = Dense(input_shape[0] * input_shape[1], activation='softmax', name='pi')(gap1)
        self.model = Model(inputs=self.input_boards, outputs=[self.pi])
        self.model.compile(
            loss=['categorical_crossentropy'],
            optimizer=Adam(0.001),
            metrics=[CategoricalAccuracy(name='accuracy')]
        )
        
    def predict(self, board):
        return self.model.predict(np.array([board]).astype('float32'))[0]
    
    def fit(self, train_data, val_data, batch_size, epochs, early_stopping_patience=10, lr_reduce_factor=0.5, lr_reduce_patience=5, min_lr=1e-8):
        train_boards, train_policys = list(zip(*train_data))
        train_boards = np.array(train_boards)
        train_policys = np.array(train_policys)
        
        val_boards, val_policys = list(zip(*val_data))
        val_boards = np.array(val_boards)
        val_policys = np.array(val_policys)
        
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=early_stopping_patience,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=lr_reduce_factor,
            patience=lr_reduce_patience,
            min_lr=min_lr,
            verbose=1
        )
        
        history = self.model.fit(
            x=train_boards,
            y=train_policys,
            validation_data=(val_boards, val_policys),
            batch_size=batch_size,
            epochs=epochs,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        return history
    
    def save_weights(self, model_name=None):
        # Ensure the data_models directory exists
        os.makedirs('othello/bots/DeepLearning/models', exist_ok=True)
        if model_name is None:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            model_name = f'model_6x6_{timestamp}.h5'
        # Check if model_name includes the directory path
        if not model_name.startswith('othello/bots/DeepLearning/models/'):
            model_name = f'othello/bots/DeepLearning/models/{model_name}'
        self.model.save_weights(model_name)
        return model_name
    
    def se_block(self, inputs, ratio=16):
        """Squeeze-and-Excitation block"""
        num_filters = inputs.shape[-1]
        se = GlobalAveragePooling2D()(inputs)
        se = Dense(num_filters // ratio, activation='relu')(se)
        se = Dense(num_filters, activation='sigmoid')(se)
        se = Reshape((1, 1, num_filters))(se)
        return multiply([inputs, se])
    
    def resnet_v1(self, inputs, num_res_blocks):
        x = inputs
        # 第一組：128 濾波器，無下採樣
        for i in range(2):
            resnet = self.resnet_layer(inputs=x, num_filter=128)
            resnet = self.resnet_layer(inputs=resnet, num_filter=128, activation=None)
            resnet = add([resnet, x])
            resnet = Activation('relu')(resnet)
            resnet = Dropout(0.3)(resnet)
            resnet = self.se_block(resnet)
            x = resnet

        # 第二組：256 濾波器，僅第一塊下採樣
        for i in range(2):
            if i == 0:
                resnet = self.resnet_layer(inputs=x, num_filter=256, strides=2)
                resnet = self.resnet_layer(inputs=resnet, num_filter=256, activation=None)
                x = self.resnet_layer(inputs=x, num_filter=256, strides=2)
            else:
                resnet = self.resnet_layer(inputs=x, num_filter=256)
                resnet = self.resnet_layer(inputs=resnet, num_filter=256, activation=None)
            resnet = add([resnet, x])
            resnet = Activation('relu')(resnet)
            resnet = Dropout(0.3)(resnet)
            resnet = self.se_block(resnet)
            x = resnet

        # 第三組：384 濾波器，無下採樣
        for i in range(2):
            if i == 0:
                resnet = self.resnet_layer(inputs=x, num_filter=384)
                resnet = self.resnet_layer(inputs=resnet, num_filter=384, activation=None)
                x = self.resnet_layer(inputs=x, num_filter=384)
            else:
                resnet = self.resnet_layer(inputs=x, num_filter=384)
                resnet = self.resnet_layer(inputs=resnet, num_filter=384, activation=None)
            resnet = add([resnet, x])
            resnet = Activation('relu')(resnet)
            resnet = Dropout(0.3)(resnet)
            resnet = self.se_block(resnet)
            x = resnet

        return x

    def resnet_layer(self, inputs, num_filter=16, kernel_size=3, strides=1, activation='relu', batch_normalization=True, conv_first=True, padding='same'):
        conv = Conv2D(num_filter,
                      kernel_size=kernel_size,
                      strides=strides,
                      padding=padding,
                      use_bias=False,
                      kernel_regularizer=l2(1e-3))
        x = inputs
        if conv_first:
            x = conv(x)
            if batch_normalization:
                x = BatchNormalization(axis=3)(x)
            if activation is not None:
                x = Activation(activation)(x)
        else:
            if batch_normalization:
                x = BatchNormalization(axis=3)(x)
            if activation is not None:
                x = Activation(activation)(x)
            x = conv(x)
        return x