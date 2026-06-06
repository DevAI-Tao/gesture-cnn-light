# 🖐️ 智能手势控制系统

基于深度学习的实时手势识别与系统控制。通过摄像头捕捉手部图像，使用 **MediaPipe** 进行手部检测，**MobileNetV3-Large** 卷积神经网络进行手势分类，并将手势映射为系统操作（启动应用、控制音量、PPT 翻页、键盘快捷键等）。

## 📸 效果展示

![训练曲线](训练曲线图.png)

## ✋ 支持的手势

| 手势 | 英文标签 | 触发功能 |
|------|----------|----------|
| 🤙 打电话 | `call` | 启动微信 |
| ✌️ 两指 | `two_up` | 启动 QQ |
| ✋ 手掌 | `palm` | 启动记事本 |
| 👍 点赞 | `like` | 音量 + |
| ✊ 拳头 | `fist` | 音量 - |
| 👌 OK | `ok` | 按下 Enter 键 |
| ✋ 停止 | `stop` | 按下 Esc 键 |
| ✌️ 和平 | `peace` | **退出程序** |

> 额外支持 **PPT 滑动翻页**：手部水平滑动触发左右方向键。

## 🏗️ 项目结构

```
GestureProject/
├── main.py                     # 主程序：实时手势识别与控制
├── model.py                    # MobileNetV3-Large 模型定义（手写实现）
├── train.py                    # 训练脚本（迁移学习）
├── predict.py                  # 单张图片推理脚本
├── class_indices.json          # 手势类别标签映射（8 类）
├── data_set/                   # 数据集目录
│   ├── train/                  # 训练集
│   └── val/                    # 验证集
├── mobilenet_v3_large.pth      # ImageNet 预训练权重
├── MobileNetV3_large.pth       # 微调后的模型权重
└── 手势/                       # 手势示例图片
```

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Windows 10/11（使用了 Windows API 控制系统音量和窗口置顶）
- 摄像头

### 安装依赖

```bash
pip install -r requirements.txt
```

### 数据集准备

按以下目录结构放置手势图片：

```
data_set/
├── train/
│   ├── call/        # 打电话手势
│   ├── fist/        # 拳头
│   ├── like/        # 点赞
│   ├── ok/          # OK
│   ├── palm/        # 手掌
│   ├── peace/       # 和平
│   ├── stop/        # 停止
│   └── two_up/      # 两指
└── val/             # 同上结构
```

### 训练模型

```bash
python train.py
```

训练策略：
- 基于 MobileNetV3-Large 迁移学习
- 冻结特征提取层，仅训练分类头
- 优化器：Adam (lr=0.0001)
- 15 个 epoch，batch size 32

训练完成后生成 `MobileNetV3_large.pth` 和 `训练曲线图.png`。

### 运行实时手势控制

```bash
python main.py
```

操作说明：
- 在摄像头前做出对应手势即可触发功能
- 手势功能冷却 3 秒（防止重复触发）
- 左右滑动手掌可翻页（冷却 0.5 秒）
- 按 `Q` 键退出程序

### 单张图片预测

```bash
# 修改 predict.py 中的 img_path 为你的图片路径后运行
python predict.py
```

## 🧠 模型架构

使用 **MobileNetV3-Large** 作为骨干网络：

- 输入尺寸：224×224×3
- 16 个倒残差块（Inverted Residual Block）
- SE（Squeeze-and-Excitation）注意力模块
- HardSwish / ReLU6 激活函数
- 分类头：960 → 1280 → Dropout(0.2) → 8
- 详细结构见 [模型结构参数表.csv](模型结构参数表.csv)

## ⚙️ 配置说明

可在 `main.py` 顶部修改以下参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CONFIDENCE_THRESHOLD` | 0.85 | 手势识别置信度阈值 |
| `SLIDE_THRESHOLD` | 60 | 滑动翻页像素阈值 |
| `SLIDE_COOLDOWN` | 0.5 | 滑动冷却时间（秒） |
| `GESTURE_COOLDOWN` | 3.0 | 手势功能冷却时间（秒） |
| `APP_PATHS` | 见代码 | 各手势对应的启动程序路径 |

## 📦 模型权重下载

本项目使用 Git LFS 管理大文件。克隆后拉取 LFS 文件：

```bash
git lfs pull
```

## 📄 许可证

本项目基于 MIT 许可证开源。详见 [LICENSE](LICENSE) 文件。

## 🙏 致谢

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) - 手部关键点检测
- [MobileNetV3](https://arxiv.org/abs/1905.02244) - 轻量级神经网络架构
- [PyTorch](https://pytorch.org/) - 深度学习框架
