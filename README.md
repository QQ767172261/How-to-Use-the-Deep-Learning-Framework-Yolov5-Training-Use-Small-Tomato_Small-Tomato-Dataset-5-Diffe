植物类——樱桃小番茄串高清数据集 1500张
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b7dbf1aab0df475dbe6c8fbde29fb53e.png)


拍摄方式：1500张高清樱桃番茄小番茄串图像，覆盖5种不同类型。

个人精准标注：每张图片都已标注好YOLO标签，标注的是西红柿和采摘点。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0e5a8b09c0fa470496d1b7df8e6931de.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/98938620ca75468bbf6d4606c49c9b24.png)
好的，接下来我将详细介绍如何使用这个樱桃小番茄串高清数据集进行YOLOv5模型的训练。我们将从数据集的准备、模型的加载、训练配置和训练过程等方面进行详细说明。

### 1. 数据集准备

#### 数据集概述
- **数据集名称**: 樱桃小番茄串高清数据集
- **数据集来源**: 专业拍摄
- **数据集内容**: 包含1500张高清图像，覆盖5种不同类型的樱桃小番茄串。
- **检测目标**: 2类检测目标，包括西红柿和采摘点。
- **数据集划分**: 假设我们将其按8:2的比例划分为训练集和验证集，即1200张训练集和300张验证集。

#### 数据集目录结构
```
Cherry-Tomato-Dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   ├── image2.jpg
│   │   └── ...
│   └── val/
│       ├── image1.jpg
│       ├── image2.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── image1.txt
    │   ├── image2.txt
    │   └── ...
    └── val/
        ├── image1.txt
        ├── image2.txt
        └── ...
```

### 2. 数据集配置文件

创建一个`data.yaml`文件，配置数据集路径和类别信息。

```yaml
# data.yaml
train: Cherry-Tomato-Dataset/images/train
val: Cherry-Tomato-Dataset/images/val

nc: 2  # 类别数量
names: ['tomato', 'picking_point']  # 类别名称
```

### 3. 训练脚本

创建一个训练脚本`train_yolov5.py`，包含数据集加载、模型加载、训练配置和训练过程。

```python
# train_yolov5.py
import torch
from yolov5.models.experimental import attempt_load
from yolov5.utils.datasets import create_dataloader
from yolov5.utils.general import check_img_size, increment_path
from yolov5.utils.torch_utils import select_device, time_synchronized
from yolov5.train import train

def train_model(data_yaml_path, model_config, epochs, batch_size, img_size, device):
    # 选择设备
    device = select_device(device)

    # 加载预训练的YOLOv5模型
    model = attempt_load(model_config, map_location=device)

    # 设置数据集路径
    data_path = data_yaml_path

    # 开始训练
    train(
        data=data_path,
        epochs=epochs,  # 训练周期数
        batch_size=batch_size,  # 每批样本数量
        imgsz=img_size,  # 输入图像尺寸
        name="yolov5_cherry_tomato",  # 输出模型的名字
        patience=10,  # 提早停止的耐心参数
        workers=4,  # 工作线程数
        device=device  # 设备（CPU或GPU）
    )

if __name__ == "__main__":
    data_yaml_path = 'data.yaml'
    model_config = 'yolov5s.pt'  # 你可以选择其他预训练模型，如'yolov5m.pt', 'yolov5l.pt'等
    epochs = 100
    batch_size = 16
    img_size = 640
    device = '0'  # 使用GPU，如果需要使用CPU，可以改为'cpu'

    train_model(data_yaml_path, model_config, epochs, batch_size, img_size, device)
```

### 4. 关键代码解释

#### 选择设备
```python
device = select_device(device)
```
- `select_device(device)`: 选择训练设备，可以是CPU或GPU。

#### 加载预训练模型
```python
model = attempt_load(model_config, map_location=device)
```
- `attempt_load(model_config, map_location=device)`: 加载预训练的YOLOv5模型。

#### 开始训练
```python
train(
    data=data_path,
    epochs=epochs,  # 训练周期数
    batch_size=batch_size,  # 每批样本数量
    imgsz=img_size,  # 输入图像尺寸
    name="yolov5_cherry_tomato",  # 输出模型的名字
    patience=10,  # 提早停止的耐心参数
    workers=4,  # 工作线程数
    device=device  # 设备（CPU或GPU）
)
```
- `train(...)`: 调用YOLOv5的训练函数，传入训练配置参数。

### 5. 运行训练脚本

确保你的数据集路径和类别信息正确无误后，运行训练脚本：

```bash
python train_yolov5.py
```

### 6. 注意事项

1. **数据集路径**：确保数据集路径正确，特别是`data.yaml`文件中的路径。
2. **模型配置**：确保模型配置文件路径正确。
3. **图像大小**：`img_size`可以根据实际需求调整，通常使用640或1280。
4. **设备**：确保设备（CPU或GPU）可用。
5. **超参数调整**：根据实际情况调整训练参数，如学习率、批量大小等，以获得最佳训练效果。

### 7. 总结

通过以上步骤，你可以使用YOLOv5训练一个针对樱桃小番茄串的高精度目标检测模型
