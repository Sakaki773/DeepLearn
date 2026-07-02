import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
os.environ["KERAS_HOME"] = os.path.join(PROJECT_DIR, ".keras")
os.environ["USERPROFILE"] = PROJECT_DIR
os.environ["MPLCONFIGDIR"] = os.path.join(PROJECT_DIR, ".matplotlib")

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
cifar10 = tf.keras.datasets.cifar10
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
# 图像数据标准化
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
# 标签数据one-hot编码
num_classes = 10
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)
# 构建简单卷积神经网络识别CIFAR-10图像
# 构建模型
model = models.Sequential()
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
model.add(layers.Dropout(0.2))
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
model.add(layers.Dropout(0.2))
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Flatten())
model.add(layers.Dense(512, activation='relu'))
model.add(layers.Dropout(0.2))
model.add(layers.Dense(10,activation='softmax'))
# 编译模型
model.compile(loss='categorical_crossentropy',
              optimizer='adam',metrics=['accuracy'])
# 模型训练
history = model.fit(x_train,y_train,epochs=50,batch_size=256,validation_split=0.2,verbose=2)
