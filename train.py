import os
import sys
import json
import torch.optim.lr_scheduler as lr_scheduler
import torch
import torch.nn as nn
from torchvision import transforms, datasets, utils
import matplotlib.pyplot as plt
import numpy as np
import torch.optim as optim
from tqdm import tqdm
import time
from sklearn.model_selection import train_test_split
from torch.utils.data import random_split
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import get_linear_schedule_with_warmup
from MasoNet import MasoNet

def set_seed(seed: int = 96):
    import numpy as np
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 固定 cudnn，保证卷积等操作确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False





def main():
    set_seed(96)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("using {} device.".format(device))

    data_transform = {
        "train": transforms.Compose([transforms.Resize((224, 224)),
                                     transforms.RandomHorizontalFlip(p=0.5),
                                     transforms.RandomVerticalFlip(p=0.5),
                                     transforms.RandomRotation(30),
                                     transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                                     transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                                     transforms.ToTensor(),
                                     transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]),

        "val": transforms.Compose([transforms.Resize((224, 224)),
                                   transforms.ToTensor(),
                                   transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])}

    image_path = r"E:\MasoNet\data"#图像存放路径
    assert os.path.exists(image_path), "{} path does not exist.".format(image_path)

    full_dataset = datasets.ImageFolder(root=os.path.join(image_path, "Training"), transform=None)
    full_num = len(full_dataset)
    print("Number of training images: {}".format(full_num))
    train_size = int(0.8 * full_num)
    val_size = full_num - train_size
    indices = list(range(full_num))
    labels = [full_dataset[i][1] for i in indices]
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=96,
        stratify=labels
    )

    train_subset = torch.utils.data.Subset(full_dataset, train_indices)
    val_subset = torch.utils.data.Subset(full_dataset, val_indices)

    class DatasetWithTransform(torch.utils.data.Dataset):
        def __init__(self, subset, transform):
            self.subset = subset
            self.transform = transform

        def __getitem__(self, index):
            x, y = self.subset[index]
            if self.transform:
                x = self.transform(x)
            return x, y

        def __len__(self):
            return len(self.subset)


    train_dataset = DatasetWithTransform(train_subset, data_transform["train"])
    val_dataset = DatasetWithTransform(val_subset, data_transform["val"])

    class_to_idx = full_dataset.class_to_idx
    cla_dict = dict((val, key) for key, val in class_to_idx.items())
    json_str = json.dumps(cla_dict, indent=1)
    with open('class_indices.json','w', encoding= 'utf-8') as json_file:
        json_file.write(json_str)
    print(f"Class indices saved : {cla_dict}")

    batch_size = 64
    nw = 0
    print('Using {} dataloader workers every process'.format(nw))

    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size, shuffle=True,
                                               num_workers=nw)

    validate_loader = torch.utils.data.DataLoader(val_dataset,
                                                  batch_size=64, shuffle=False,
                                                  num_workers=nw)

    print("using {} images for training, {} images for validation.".format(train_size, val_size))
    net = MasoNet(num_classes=4).to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = optim.Adam(net.parameters(), lr=0.001, betas=(0.9, 0.999), eps=1e-08, weight_decay=0.0005)
    # optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)

    epochs = 100
    train_steps = len(train_loader)
    total_steps = epochs * train_steps
    warmup_proportion = 0.1
    warmup_steps = int(total_steps * warmup_proportion)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,  # Warm-up的步数
        num_training_steps=total_steps,  # 总训练步数
        last_epoch=-1
    )
    # scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    save_path = r"E:\MasoNet\best.pth"
    best_acc = 0.0
    train_steps = len(train_loader)
    train_loss_list = []
    val_loss_list = []
    train_acc_list = []
    val_acc_list = []
    lr_list = []
    for epoch in range(epochs):
        net.train()
        running_loss = 0.0
        running_corrects = 0
        train_bar = tqdm(train_loader, file=sys.stdout)
        for step, data in enumerate(train_bar):
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = net(images)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            lr_list.append(optimizer.param_groups[0]['lr'])
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            running_corrects += torch.sum(preds == labels.data)
            train_bar.desc = "train epoch[{}/{}] loss:{:.3f}".format(epoch + 1, epochs, loss.item())

        train_loss = running_loss / train_steps
        train_acc = running_corrects.double() / train_size
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc.item())

        net.eval()
        val_loss = 0.0
        val_corrects = 0
        with torch.no_grad():
            val_bar = tqdm(validate_loader, file=sys.stdout)
            for val_data in val_bar:
                val_images, val_labels = val_data
                val_images, val_labels = val_images.to(device), val_labels.to(device)
                outputs = net(val_images)
                loss = loss_function(outputs, val_labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_corrects += torch.sum(preds == val_labels.data)

        val_loss /= len(validate_loader)
        val_acc = val_corrects.double() / val_size
        val_loss_list.append(val_loss)
        val_acc_list.append(val_acc.item())

        # 打印日志
        print('[epoch %d] train_loss: %.3f  train_acc: %.3f  val_loss: %.3f  val_acc: %.3f  lr: %.6f' %
              (epoch + 1, train_loss, train_acc, val_loss, val_acc, optimizer.param_groups[0]['lr']))

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(net.state_dict(), save_path)

    with open('train_log.txt', 'w') as f:
        f.write("Epoch\tTrain Loss\tVal Loss\tTrain Acc\tVal Acc\n")
        for epoch in range(epochs):
            f.write(f"{epoch + 1}\t{train_loss_list[epoch]:.4f}\t{val_loss_list[epoch]:.4f}\t{train_acc_list[epoch]:.4f}\t{val_acc_list[epoch]:.4f}\n")
        plt.figure(figsize=(15, 10))
        plt.subplot(2, 2, 1)
        plt.plot(range(1, epochs + 1), train_loss_list, label='Train Loss', color='blue')
        plt.plot(range(1, epochs + 1), val_loss_list, label='Val Loss', color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 2)
        plt.plot(range(1, epochs + 1), train_acc_list, label='Train Acc', color='blue')
        plt.plot(range(1, epochs + 1), val_acc_list, label='Val Acc', color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.title('Training and Validation Accuracy')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 3)
        plt.plot(range(len(lr_list)), lr_list, label='Learning Rate', color='green')
        plt.xlabel('Step')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule (Warm-up + Linear Decay)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.subplot(2, 2, 4)
        plt.plot(range(1, epochs + 1), np.array(train_acc_list) * 100, label='Train Acc (%)', color='blue')
        plt.plot(range(1, epochs + 1), np.array(val_acc_list) * 100, label='Val Acc (%)', color='red')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('Accuracy (Percentage)')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('train_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        print('Finished Training')

if __name__ == '__main__':
   main()