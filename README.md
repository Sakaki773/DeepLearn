# task1.py 深度学习入门学习笔记

本文档以 `task1.py` 为例，解释一个最基础的图像分类深度学习程序由哪些部分组成、每部分代码在做什么，以及运行日志中的输出应该怎么看。

这个例子使用 TensorFlow/Keras 搭建了一个简单的卷积神经网络（CNN），在 CIFAR-10 数据集上训练模型，让模型学会识别 10 类小图片。

## 目录中的文件

| 文件 | 说明 |
| --- | --- |
| `task1.py` | 主程序，负责加载数据、预处理数据、搭建模型、编译模型、训练模型。 |
| `task1_run.out.log` | 程序的标准输出日志，记录每一轮训练的损失和准确率。 |
| `task1_run.err.log` | TensorFlow 的运行环境日志，包含 GPU/DirectML 初始化信息。名字里有 `err`，但里面大多不是错误。 |
| `.keras/` | Keras 本地缓存目录，通常会保存下载的数据集。 |

## 这个程序整体在做什么

深度学习训练通常可以理解成下面这条流水线：

```text
准备环境
  -> 加载数据集
  -> 数据预处理
  -> 搭建神经网络模型
  -> 设置训练规则
  -> 开始训练
  -> 观察训练结果
```

`task1.py` 基本就是按照这个顺序写的。

## task1.py 逐段说明

### 1. 导入 os，并设置项目目录

```python
import os

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
```

这部分是普通 Python 代码，不是深度学习专属内容。

`__file__` 表示当前 Python 文件的路径。`os.path.abspath(__file__)` 会得到 `task1.py` 的绝对路径。`os.path.dirname(...)` 会取得文件所在的目录，也就是当前项目目录。

假设当前文件路径是：

```text
G:\Important_File\DeepLearning\task1.py
```

那么 `PROJECT_DIR` 大致就是：

```text
G:\Important_File\DeepLearning
```

后续设置缓存目录时会用到它。

### 2. 设置 Keras、用户目录、Matplotlib 缓存目录

```python
os.environ["KERAS_HOME"] = os.path.join(PROJECT_DIR, ".keras")
os.environ["USERPROFILE"] = PROJECT_DIR
os.environ["MPLCONFIGDIR"] = os.path.join(PROJECT_DIR, ".matplotlib")
```

这几行是在设置环境变量，目的是让程序运行时产生的缓存文件尽量放到当前项目目录下。

| 环境变量 | 作用 |
| --- | --- |
| `KERAS_HOME` | 指定 Keras 的缓存目录。CIFAR-10 数据集通常会下载或缓存到这里。 |
| `USERPROFILE` | 在 Windows 上表示用户目录。这里改成项目目录，避免某些库写入系统用户目录。 |
| `MPLCONFIGDIR` | 指定 Matplotlib 的配置和缓存目录。 |

这部分不是模型训练的核心逻辑，但可以让项目更“自包含”，方便你知道程序生成的文件在哪里。

### 3. 导入深度学习和画图库

```python
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
```

| 代码 | 作用 |
| --- | --- |
| `import tensorflow as tf` | 导入 TensorFlow 主库。TensorFlow 是底层深度学习框架。 |
| `from tensorflow.keras import layers, models` | 从 Keras 中导入常用的模型和层。Keras 是 TensorFlow 中更方便使用的高级接口。 |
| `import matplotlib.pyplot as plt` | 导入画图库。当前代码没有真正使用它，但以后可以用来画训练曲线。 |

你可以简单理解为：

```text
TensorFlow 负责计算和训练
Keras 负责更方便地搭模型
Matplotlib 负责画图
```

### 4. 加载 CIFAR-10 数据集

```python
cifar10 = tf.keras.datasets.cifar10
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
```

这里加载的是 CIFAR-10，这是一个经典的图像分类数据集。

CIFAR-10 一共有 10 个类别：

| 编号 | 英文类别 | 中文理解 |
| --- | --- | --- |
| 0 | airplane | 飞机 |
| 1 | automobile | 汽车 |
| 2 | bird | 鸟 |
| 3 | cat | 猫 |
| 4 | deer | 鹿 |
| 5 | dog | 狗 |
| 6 | frog | 青蛙 |
| 7 | horse | 马 |
| 8 | ship | 船 |
| 9 | truck | 卡车 |

加载完成后，会得到 4 个变量：

| 变量 | 含义 | 数据量 | 形状 |
| --- | --- | ---: | --- |
| `x_train` | 训练图片 | 50000 张 | `(50000, 32, 32, 3)` |
| `y_train` | 训练标签 | 50000 个 | `(50000, 1)` |
| `x_test` | 测试图片 | 10000 张 | `(10000, 32, 32, 3)` |
| `y_test` | 测试标签 | 10000 个 | `(10000, 1)` |

其中 `(32, 32, 3)` 的意思是：

```text
32：图片高度
32：图片宽度
3 ：RGB 三个颜色通道
```

也就是说，CIFAR-10 的图片都很小，每张是 `32 x 32` 的彩色图。

### 5. 图像数据标准化/归一化

```python
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0
```

原始图片的像素值一般是 `0-255`：

```text
0   表示最暗
255 表示最亮
```

神经网络更喜欢处理比较小、比较稳定的数值，所以这里除以 `255.0`，把像素值缩放到 `0-1`：

```text
0   -> 0.0
128 -> 0.5019 左右
255 -> 1.0
```

这一步很重要。很多深度学习模型在训练前都会做类似的数据归一化。

当前 `task1.py` 里的中文注释出现了乱码，例如：

```python
# 鍥惧儚鏁版嵁鏍囧噯鍖?
```

它原本想表达的意思应该是：

```python
# 图像数据标准化
```

乱码通常是文件编码或终端编码不一致造成的，不影响这行下面的 Python 代码运行。

### 6. 标签 one-hot 编码

```python
num_classes = 10
y_train = tf.keras.utils.to_categorical(y_train, num_classes)
y_test = tf.keras.utils.to_categorical(y_test, num_classes)
```

原始标签是一个数字，例如：

```text
3
```

它表示第 3 类，也就是 cat。

但是模型最后输出的是 10 个类别的概率，例如：

```text
[0.01, 0.02, 0.04, 0.80, 0.01, 0.05, 0.01, 0.02, 0.02, 0.02]
```

为了和模型输出匹配，需要把数字标签转换成 one-hot 向量。

例如类别 `3` 会变成：

```text
[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
```

这个向量长度是 10，只有正确类别的位置是 `1`，其他位置都是 `0`。

### 7. 创建顺序模型

```python
model = models.Sequential()
```

`Sequential` 表示顺序模型。它的特点是：一层接一层往后堆。

可以想象成：

```text
输入图片
  -> 第 1 层
  -> 第 2 层
  -> 第 3 层
  -> ...
  -> 输出分类结果
```

对于入门 CNN，这种写法非常直观。

### 8. 第一层卷积层 Conv2D

```python
model.add(layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)))
```

这是模型的第一层，也是第一层卷积层。

参数解释：

| 参数 | 含义 |
| --- | --- |
| `32` | 使用 32 个卷积核，也就是提取 32 种局部特征。 |
| `(3, 3)` | 每个卷积核大小是 `3 x 3`。 |
| `activation='relu'` | 使用 ReLU 激活函数，引入非线性。 |
| `input_shape=(32, 32, 3)` | 输入图片形状是 `32 x 32 x 3`。 |

卷积层的作用是从图片中提取局部特征，比如边缘、颜色变化、简单纹理等。

因为这里没有设置 `padding='same'`，Keras 默认使用 `padding='valid'`。所以图片尺寸会从 `32 x 32` 变成 `30 x 30`。

输出大致是：

```text
32 x 32 x 3
  -> Conv2D
30 x 30 x 32
```

### 9. 第一层 Dropout

```python
model.add(layers.Dropout(0.2))
```

`Dropout(0.2)` 表示训练时随机让 20% 的神经元暂时失效。

它的作用是缓解过拟合。

你可以把它理解成：训练时不要让模型太依赖某几个固定特征，而是逼着模型学得更稳健。

注意：Dropout 只在训练时生效，验证和预测时不会随机丢弃神经元。

### 10. 第二层卷积层 Conv2D

```python
model.add(layers.Conv2D(64, (3, 3), activation='relu'))
```

这是第二层卷积层。

相比第一层，它使用了更多卷积核：

```text
第一层：32 个卷积核
第二层：64 个卷积核
```

这意味着模型会提取更多、更复杂的特征。

输入输出形状大致是：

```text
30 x 30 x 32
  -> Conv2D
28 x 28 x 64
```

### 11. 第二层 Dropout

```python
model.add(layers.Dropout(0.2))
```

这一层继续做正则化，目的还是减少过拟合。

### 12. 最大池化层 MaxPooling2D

```python
model.add(layers.MaxPooling2D((2, 2)))
```

池化层会降低特征图的尺寸。

这里的 `(2, 2)` 表示每个 `2 x 2` 区域取最大值。

输入输出大致是：

```text
28 x 28 x 64
  -> MaxPooling2D(2x2)
14 x 14 x 64
```

池化层的作用：

1. 减少计算量。
2. 降低后续参数数量。
3. 保留重要特征，弱化细微位置变化的影响。

### 13. Flatten 展平层

```python
model.add(layers.Flatten())
```

卷积层和池化层输出的是三维特征图：

```text
14 x 14 x 64
```

全连接层需要一维向量输入，所以要用 `Flatten()` 展平：

```text
14 x 14 x 64 = 12544
```

也就是把一个三维特征图变成长度为 `12544` 的向量。

### 14. 全连接层 Dense(512)

```python
model.add(layers.Dense(512, activation='relu'))
```

`Dense` 是全连接层。

这里的 `512` 表示这一层有 512 个神经元。它会综合前面卷积层提取出的特征，用于最终分类。

需要注意：这个模型大部分参数都集中在这一层。

参数数量大约是：

```text
12544 x 512 + 512 = 6,423,040
```

这也是当前模型容易过拟合的一个原因。

### 15. 第三层 Dropout

```python
model.add(layers.Dropout(0.2))
```

全连接层参数很多，因此这里再加一层 Dropout，用来降低过拟合风险。

不过从实际日志看，`Dropout(0.2)` 仍然不够，模型后期还是明显过拟合。

### 16. 输出层 Dense(10, softmax)

```python
model.add(layers.Dense(10,activation='softmax'))
```

这是最终输出层。

参数解释：

| 参数 | 含义 |
| --- | --- |
| `10` | 输出 10 个值，对应 CIFAR-10 的 10 个类别。 |
| `softmax` | 把 10 个输出转换成概率，所有概率加起来等于 1。 |

例如模型可能输出：

```text
[0.01, 0.03, 0.04, 0.75, 0.02, 0.08, 0.01, 0.02, 0.02, 0.02]
```

最大值在第 3 个类别，所以模型认为这张图最可能是 cat。

### 17. 编译模型

```python
model.compile(loss='categorical_crossentropy',
              optimizer='adam',metrics=['accuracy'])
```

搭好模型之后，还不能直接训练。需要先告诉模型：

```text
错了怎么算？
怎么更新参数？
训练时看什么指标？
```

对应到代码就是：

| 参数 | 含义 |
| --- | --- |
| `loss='categorical_crossentropy'` | 使用多分类交叉熵损失函数。适合 one-hot 多分类任务。 |
| `optimizer='adam'` | 使用 Adam 优化器来更新模型参数。 |
| `metrics=['accuracy']` | 训练过程中显示准确率。 |

损失函数 `loss` 可以理解为模型的“错误程度”。一般来说，loss 越低越好。

准确率 `accuracy` 可以理解为模型分类正确的比例。一般来说，accuracy 越高越好。

### 18. 训练模型

```python
history = model.fit(x_train,y_train,epochs=50,batch_size=256,validation_split=0.2,verbose=2)
```

这是整个程序最核心的一行：开始训练。

参数解释：

| 参数 | 含义 |
| --- | --- |
| `x_train` | 输入训练图片。 |
| `y_train` | 输入训练标签。 |
| `epochs=50` | 把训练数据完整训练 50 遍。 |
| `batch_size=256` | 每次取 256 张图片训练一次。 |
| `validation_split=0.2` | 从训练集中划出 20% 作为验证集。 |
| `verbose=2` | 每个 epoch 输出一行训练结果。 |

因为 CIFAR-10 训练集有 50000 张图片，`validation_split=0.2` 后：

```text
实际用于训练：40000 张
用于验证：10000 张
```

每个 batch 是 256 张，所以每轮大约有：

```text
40000 / 256 = 156.25
```

Keras 会向上处理，所以日志里看到的是：

```text
157/157
```

## 模型结构总览

当前模型可以概括为：

```text
输入图片 32x32x3
  -> Conv2D, 32 个 3x3 卷积核, ReLU
  -> Dropout 0.2
  -> Conv2D, 64 个 3x3 卷积核, ReLU
  -> Dropout 0.2
  -> MaxPooling2D 2x2
  -> Flatten
  -> Dense 512, ReLU
  -> Dropout 0.2
  -> Dense 10, Softmax
  -> 输出 10 类概率
```

大致参数量：

| 层 | 参数量 |
| --- | ---: |
| 第一层 `Conv2D(32)` | 896 |
| 第二层 `Conv2D(64)` | 18,496 |
| `Dense(512)` | 6,423,040 |
| 输出层 `Dense(10)` | 5,130 |
| 总计 | 6,447,562 |

你会发现，全连接层 `Dense(512)` 占了绝大多数参数。

## 输出日志怎么看

`task1_run.out.log` 中每一轮的输出类似：

```text
Epoch 9/50
157/157 - 8s - loss: 0.5010 - accuracy: 0.8272 - val_loss: 0.9014 - val_accuracy: 0.7025
```

逐个解释：

| 字段 | 解释 |
| --- | --- |
| `Epoch 9/50` | 当前是第 9 轮，总共计划训练 50 轮。 |
| `157/157` | 当前 epoch 里一共训练了 157 个 batch。 |
| `8s` | 这一轮训练大约用了 8 秒。 |
| `loss` | 训练集损失，越低越好。 |
| `accuracy` | 训练集准确率，越高越好。 |
| `val_loss` | 验证集损失，越低越好。 |
| `val_accuracy` | 验证集准确率，越高越好。 |

其中最重要的是区分：

```text
accuracy     ：模型在训练集上的表现
val_accuracy ：模型在验证集上的表现
```

训练集是模型直接学习过的数据。验证集是从训练数据里留出来的一部分，模型没有直接用它更新参数，所以它更能反映模型面对“没见过的数据”时的能力。

## 本次训练结果总结

从日志看，模型完成了 50 轮训练。

关键结果如下：

| 指标 | 轮次 | 数值 |
| --- | ---: | ---: |
| 最高验证准确率 | Epoch 9 | `0.7025` |
| 最低验证损失 | Epoch 7 | `0.8903` |
| 最后一轮训练准确率 | Epoch 50 | `0.9857` |
| 最后一轮训练损失 | Epoch 50 | `0.0446` |
| 最后一轮验证准确率 | Epoch 50 | `0.6883` |
| 最后一轮验证损失 | Epoch 50 | `1.7306` |

可以分阶段理解。

### 阶段一：前几轮快速学习

前几轮日志：

```text
Epoch 1/50
loss: 1.7647 - accuracy: 0.3686 - val_loss: 1.4495 - val_accuracy: 0.5075

Epoch 5/50
loss: 0.8614 - accuracy: 0.7013 - val_loss: 0.9546 - val_accuracy: 0.6728
```

第 1 轮时，训练准确率只有 `36.86%`，验证准确率是 `50.75%`。

到第 5 轮时，训练准确率已经到 `70.13%`，验证准确率到 `67.28%`。

这说明模型确实在学习，卷积神经网络开始从图片中提取有用特征。

### 阶段二：第 7 到第 10 轮附近达到较好泛化效果

关键日志：

```text
Epoch 7/50
loss: 0.6678 - accuracy: 0.7685 - val_loss: 0.8903 - val_accuracy: 0.6933

Epoch 9/50
loss: 0.5010 - accuracy: 0.8272 - val_loss: 0.9014 - val_accuracy: 0.7025

Epoch 10/50
loss: 0.4363 - accuracy: 0.8486 - val_loss: 0.9096 - val_accuracy: 0.7000
```

第 7 轮的验证损失最低，为 `0.8903`。

第 9 轮的验证准确率最高，为 `70.25%`。

这说明如果只看验证集表现，比较好的模型大概出现在第 7 到第 10 轮之间。

### 阶段三：后期出现明显过拟合

后面几轮日志：

```text
Epoch 20/50
loss: 0.1225 - accuracy: 0.9581 - val_loss: 1.2501 - val_accuracy: 0.6950

Epoch 30/50
loss: 0.0705 - accuracy: 0.9761 - val_loss: 1.4703 - val_accuracy: 0.6945

Epoch 50/50
loss: 0.0446 - accuracy: 0.9857 - val_loss: 1.7306 - val_accuracy: 0.6883
```

可以看到：

```text
训练准确率：越来越高，最后到 98.57%
验证准确率：没有继续提高，最后只有 68.83%
验证损失：持续升高，最后到 1.7306
```

这就是典型的过拟合。

过拟合的意思是：模型越来越会“记住训练集”，但面对没见过的图片时，并没有变得更强。

一个简单判断方法：

```text
如果 accuracy 很高，但 val_accuracy 明显低很多，通常说明过拟合。
如果 loss 很低，但 val_loss 越来越高，也通常说明过拟合。
```

本次最后一轮对比：

| 数据 | loss | accuracy |
| --- | ---: | ---: |
| 训练集 | `0.0446` | `0.9857` |
| 验证集 | `1.7306` | `0.6883` |

差距非常明显。

## task1_run.err.log 说明

`task1_run.err.log` 里面的内容看起来像错误，但本次大部分只是 TensorFlow 的环境信息。

例如：

```text
DirectML device enumeration: found 1 compatible adapters.
DirectML: creating device on adapter 0 (NVIDIA GeForce GTX 1650)
Created TensorFlow device ... GPU:0 ...
```

这说明 TensorFlow 识别到了你的显卡，并通过 DirectML 创建了 GPU 设备。

你的日志显示使用的是：

```text
NVIDIA GeForce GTX 1650
```

还可以看到：

```text
Created TensorFlow device ... with 10177 MB memory
```

这表示 TensorFlow 成功创建了可用的 GPU 设备。

日志中的下面这些信息一般不用紧张：

```text
Could not identify NUMA node of platform GPU ID 0, defaulting to 0.
Plugin optimizer for device_type GPU is enabled.
```

它们通常是 TensorFlow 在 Windows/DirectML 环境下的提示信息，不代表 Python 程序崩溃。

真正的程序错误一般会出现类似下面的内容：

```text
Traceback (most recent call last):
  ...
Error / Exception ...
```

本次 `task1_run.err.log` 没有看到这种 traceback，所以程序是正常跑完的。

## 这个例子里容易混淆的概念

### 训练集、验证集、测试集

当前代码加载了训练集和测试集：

```python
(x_train, y_train), (x_test, y_test) = cifar10.load_data()
```

但是训练时又写了：

```python
validation_split=0.2
```

所以实际发生的是：

```text
CIFAR-10 原始训练集 50000 张
  -> 40000 张真正用于训练
  -> 10000 张作为验证集

CIFAR-10 原始测试集 10000 张
  -> 当前代码加载了，但还没有使用
```

因此，日志里的 `val_accuracy` 是验证集准确率，不是测试集准确率。

如果想看测试集准确率，需要额外加：

```python
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
print("test_loss:", test_loss)
print("test_acc:", test_acc)
```

### loss 和 accuracy

`accuracy` 很直观，表示分类正确的比例。

`loss` 不完全等同于错误率，它是模型输出概率和真实标签之间的差距。即使预测类别正确，如果模型不够自信，loss 也可能不低；如果模型非常自信但预测错了，loss 会很高。

所以观察训练时通常两个都看：

```text
accuracy / val_accuracy 看分类对不对
loss / val_loss 看模型预测概率是否越来越合理
```

### 为什么训练准确率能到 98%，验证准确率只有 69%？

因为模型参数很多，尤其是 `Dense(512)` 这一层有 600 多万个参数。它有足够能力把训练集拟合得很好。

但是 CIFAR-10 图片变化很多，简单 CNN 如果没有更强的数据增强、更合理的结构或早停机制，就容易记住训练集细节，而不是学到足够通用的图像规律。

## 当前代码的不足

### 1. 训练轮数太多，后期过拟合

从日志看，第 9 轮附近验证准确率最好，后面训练到第 50 轮并没有带来更好的验证效果。

### 2. 没有 EarlyStopping

可以加入早停：如果验证集指标连续多轮没有提升，就自动停止训练。

### 3. 没有保存最佳模型

当前训练结束后，模型权重没有保存。程序退出后，训练结果就没了。

### 4. 没有测试集评估

`x_test` 和 `y_test` 已经加载，但没有使用。严格来说，训练结束后应该在测试集上评估一次。

### 5. 没有画训练曲线

代码导入了 Matplotlib，但没有画图。后续可以画出：

```text
训练准确率 vs 验证准确率
训练损失   vs 验证损失
```

这样能很直观看到过拟合从什么时候开始。

## 一个更适合学习的后续改进方向

如果你想在这个例子上继续学习，建议下一步不要一下子改得太复杂，可以按这个顺序来：

1. 加 `model.summary()`，观察每一层输出形状和参数数量。
2. 加 `model.evaluate(x_test, y_test)`，得到测试集准确率。
3. 用 Matplotlib 画出训练曲线。
4. 加 `EarlyStopping`，观察是否会提前停止。
5. 加 `ModelCheckpoint`，保存验证集表现最好的模型。
6. 加简单数据增强，例如随机水平翻转、随机平移。
7. 改进网络结构，例如增加卷积块，减少过大的全连接层。

这样学习路线会比较清晰：先看懂当前模型，再一点点观察每个改动带来的影响。

## 本例最重要的学习结论

这个程序展示了一个完整的深度学习训练流程：

```text
数据 -> 预处理 -> 模型 -> 编译 -> 训练 -> 日志分析
```

从运行结果看，模型确实学到了 CIFAR-10 的图像特征，验证集最高准确率约为 `70.25%`。但它也明显过拟合：训练准确率最终达到 `98.57%`，验证准确率却只有 `68.83%`。

所以，这个例子非常适合用来理解两个核心概念：

```text
模型能学会训练集，不代表它一定能泛化到新数据。
深度学习不只看训练准确率，更要看验证集和测试集表现。
```
