import os
import sys
import json
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from tqdm import tqdm

from model import mobilenet_v3_large  # 也可选择 mobilenet_v3_small

def main():
    # 设置matplotlib后端（解决无界面环境绘图问题）
    plt.switch_backend('Agg')

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    batch_size = 32
    epochs = 15

    # 初始化记录列表
    train_loss_list = []
    val_acc_list = []
    epoch_list = []

    data_transform = {
        "train": transforms.Compose([transforms.RandomResizedCrop(224),
                                     transforms.RandomHorizontalFlip(),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),
        "val": transforms.Compose([transforms.Resize(256),
                                   transforms.CenterCrop(224),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}

    data_root = os.path.abspath(os.path.join(os.getcwd(), "../.."))  # get data root path
    image_path = "data_set"  # flower data set path
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)
    train_dataset = datasets.ImageFolder(root=os.path.join(image_path, "train"),
                                         transform=data_transform["train"])
    train_num = len(train_dataset)

    flower_list = train_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in flower_list.items())
    # write dict into json file
    json_str = json.dumps(cla_dict, indent=4)
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json_str)

    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw)

    validate_dataset = datasets.ImageFolder(root=os.path.join(image_path, "val"),
                                            transform=data_transform["val"])
    val_num = len(validate_dataset)
    validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size, shuffle=False,
                                                  num_workers=nw)

    print("using {} images for training, {} images for validation.".format(train_num,
                                                                           val_num))

    # 指定分类数为8
    net = mobilenet_v3_large(num_classes=8)

    # 加载 MobileNetV3 预训练权重
    model_weight_path = "./mobilenet_v3_large.pth"
    if os.path.exists(model_weight_path):
        pre_weights = torch.load(model_weight_path, map_location='cpu', weights_only=True)
        # 过滤掉分类器层的权重,将1000类改为8类）
        pre_dict = {k: v for k, v in pre_weights.items() if net.state_dict()[k].numel() == v.numel()}
        missing_keys, unexpected_keys = net.load_state_dict(pre_dict, strict=False)
        print(f"Missing keys: {missing_keys}")  # 可查看未加载的层（主要是分类器层，正常）
        print(f"Unexpected keys: {unexpected_keys}")
    else:
        print(f"Warning: {model_weight_path} not found, training from scratch!")

    # 冻结特征提取层权重
    for param in net.features.parameters():
        param.requires_grad = False

    net.to(device)

    # 定义损失函数
    loss_function = nn.CrossEntropyLoss()

    # 构造优化器（仅优化可训练参数）
    params = [p for p in net.parameters() if p.requires_grad]
    optimizer = optim.Adam(params, lr=0.0001)

    best_acc = 0.0
    save_path = './MobileNetV3_large.pth'
    train_steps = len(train_loader)

    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)
        for step, data in enumerate(train_bar):
            images, labels = data
            optimizer.zero_grad()
            logits = net(images.to(device))
            loss = loss_function(logits, labels.to(device))
            loss.backward()
            optimizer.step()

            # print statistics
            running_loss += loss.item()

            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1,
                                                                     epochs,
                                                                     loss)
        # validate
        net.eval()
        acc = 0.0  # accumulate accurate number / epoch
        with torch.no_grad():
            val_bar = tqdm(validate_loader, file=sys.stdout)
            for val_data in val_bar:
                val_images, val_labels = val_data
                outputs = net(val_images.to(device))
                # loss = loss_function(outputs, test_labels)
                predict_y = torch.max(outputs, dim=1)[1]
                acc += torch.eq(predict_y, val_labels.to(device)).sum().item()

                val_bar.desc = "valid epoch[{}/{}]".format(epoch + 1,
                                                           epochs)
        val_accurate = acc / val_num
        # 记录每个epoch的指标
        epoch_list.append(epoch + 1)
        train_loss_list.append(running_loss / train_steps)
        val_acc_list.append(val_accurate)

        print('[epoch %d] train_loss: %.3f  val_accuracy: %.3f' %
              (epoch + 1, running_loss / train_steps, val_accurate))

        if val_accurate > best_acc:
            best_acc = val_accurate
            torch.save(net.state_dict(), save_path)

    print('Finished Training')

    # ========== 绘制训练曲线 ==========
    # 创建画布
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 绘制训练损失曲线
    ax1.plot(epoch_list, train_loss_list, 'b-', label='Train Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training Loss Curve')
    ax1.legend()
    ax1.grid(True)

    # 绘制验证准确率曲线
    ax2.plot(epoch_list, val_acc_list, 'r-', label='Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.set_title('Validation Accuracy Curve')
    ax2.legend()
    ax2.grid(True)

    # 保存图片
    plt.tight_layout()
    plt.savefig('./training_curves.png', dpi=300, bbox_inches='tight')
    print("Training curves saved to ./training_curves.png")

    # 如果是有界面环境，可显示图片
    # plt.show()

    # 可选：将指标数据保存为json文件
    metrics_data = {
        "epochs": epoch_list,
        "train_loss": train_loss_list,
        "val_accuracy": val_acc_list
    }
    with open('./training_metrics.json', 'w') as f:
        json.dump(metrics_data, f, indent=4)
    print("Training metrics saved to ./training_metrics.json")


if __name__ == '__main__':
    main()