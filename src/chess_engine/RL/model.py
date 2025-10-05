from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, Input, regularizers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import CategoricalCrossentropy, MeanSquaredError





# Config for the hyperparameters of the model
@dataclass
class PVConfig:
    learning_rate: float = 0.001
    n_moves: int = 4096  # 64 from-squares * 64 to-squares
    l2_reg: float = 1e-4  # L2 regularization factor
    channels_last: bool = True  # Tensor shape format
    policy_loss_weight: float = 1.0  # Weight for policy loss
    value_loss_weight: float = 1.0  # Weight for value loss

    def input_shape(self) -> Tuple[int, int, int]:
    # channels-last (H, W, C)
       return (8, 8, 12)

    @staticmethod
    def to_channels_last(x_12_8_8: np.ndarray) -> np.ndarray:
        '''
         Convert your encoder output (12, 8, 8) to TF channels-last (8, 8, 12).
        '''
        assert x_12_8_8.shape == (12, 8, 8), f"Expected (12,8,8), got {x_12_8_8.shape}"
        return np.transpose(x_12_8_8, (1, 2, 0)).astype(np.float32)
    

    # Build the model

def build_model(config: PVConfig) -> Model:

    kr = regularizers.l2(config.l2_reg)

    # Input: channels-last (H, W, C) = (8, 8, 12)
    inputs = Input(shape = config.input_shape(), name="board_input")

    # Shared convolutional base
    x = layers.Conv2D(64, (3, 3), padding='same', use_bias = False, kernel_regularizer=kr)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(128, (3, 3), padding='same', use_bias = False, kernel_regularizer=kr)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(256, (3, 3), padding='same', use_bias = False, kernel_regularizer=kr)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    # Policy head
    p = layers.Conv2D(2, (1, 1), padding='same', use_bias = False, kernel_regularizer=kr)(x)
    p = layers.BatchNormalization()(p)
    p = layers.ReLU()(p)
    p = layers.Flatten()(p)
    policy_outputs = layers.Dense(config.n_moves, name='policy_output')(p)

    # Value head
    v  = layers.Conv2D(1, (1, 1), padding='same', use_bias = False, kernel_regularizer=kr)(x)
    v  = layers.BatchNormalization()(v)
    v  = layers.ReLU()(v)
    v  = layers.Flatten()(v)
    v  = layers.Dense(256, activation='relu', kernel_regularizer=kr)(v)
    value_outputs = layers.Dense(1, activation='tanh', name='value_output')(v)


    model = Model(inputs=inputs, outputs=[policy_outputs, value_outputs], name="pv_net")# Policy-Value Network
    return model

def compile_model(model: Model, config: PVConfig):
    optimizer = Adam(learning_rate=config.learning_rate)

    losses = {
        'policy_output': CategoricalCrossentropy(from_logits=True),
        'value_output': MeanSquaredError()
    }
    loss_weights = {
        'policy_output': config.policy_loss_weight,
        'value_output': config.value_loss_weight
    }
    model.compile(optimizer=optimizer, loss=losses, loss_weights=loss_weights)
    return model

                     
                     







@tf.function
def forward(model: Model, x_b_8_8_12: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    '''
    Forward pass through the model. 
    Input shape: (B, 8, 8, 12) if channels_last else (B, 12, 8, 8)
    Output: policy logits (B, n_moves), value (B, 1)
    ''' 
    policy_logits, value = model(x_b_8_8_12, training=False)
    return policy_logits, value

def make_policy_value_net(config: PVConfig) -> Model:
    model = build_model(config)
    model = compile_model(model, config)
    return model


    

