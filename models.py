import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def accuracy(yhat, labels):
    _, indices = yhat.max(1)
    return (indices == labels).sum().data.item() / float(len(labels))


class Log_Reg(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(Log_Reg, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        x = self.linear(x)
        x = F.softmax(x, dim=1)
        return x


class FFN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FFN, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = F.softmax(x, dim=1)
        return x


class FFN_4layers(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, hidden_dim3, output_dim):
        super(FFN_4layers, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim1)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.linear3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.linear4 = nn.Linear(hidden_dim3, output_dim)

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.relu(self.linear2(x))
        x = self.relu(self.linear3(x))
        x = self.linear4(x)
        return F.softmax(x, dim=1)


class FFN_withbndropout(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(FFN_withbndropout, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.linear2 = nn.Linear(hidden_dim, output_dim)
        self.bn2 = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.linear1(x))))
        x = self.bn2(self.linear2(x))
        return F.softmax(x, dim=1)


class FFN_withbndropout_4layers(nn.Module):
    def __init__(self, input_dim, hidden_dim1, hidden_dim2, hidden_dim3, output_dim):
        super(FFN_withbndropout_4layers, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim1)
        self.bn1 = nn.BatchNorm1d(hidden_dim1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)
        self.linear2 = nn.Linear(hidden_dim1, hidden_dim2)
        self.bn2 = nn.BatchNorm1d(hidden_dim2)
        self.linear3 = nn.Linear(hidden_dim2, hidden_dim3)
        self.bn3 = nn.BatchNorm1d(hidden_dim3)
        self.linear4 = nn.Linear(hidden_dim3, output_dim)
        self.bn4 = nn.BatchNorm1d(output_dim)

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.linear1(x))))
        x = self.dropout(self.relu(self.bn2(self.linear2(x))))
        x = self.dropout(self.relu(self.bn3(self.linear3(x))))
        x = self.bn4(self.linear4(x))
        return F.softmax(x, dim=1)


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.out = nn.Linear(32, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)
        x = self.out(x)
        return F.softmax(x, dim=1)


def build_model(model_name, input_dim, num_classes, device, hidden_dim=100):
    if model_name in ('Log_Reg', 'LogReg'):
        return Log_Reg(input_dim=input_dim, output_dim=num_classes).to(device)
    if model_name == 'FFN':
        return FFN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes).to(device)
    if model_name == 'FFN_4layers':
        return FFN_4layers(
            input_dim=input_dim, hidden_dim1=100, hidden_dim2=100, hidden_dim3=100, output_dim=num_classes
        ).to(device)
    if model_name == 'FFN_withbndropout':
        return FFN_withbndropout(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=num_classes).to(device)
    if model_name == 'FFN_withbndropout_4layers':
        return FFN_withbndropout_4layers(
            input_dim=input_dim, hidden_dim1=100, hidden_dim2=500, hidden_dim3=100, output_dim=num_classes
        ).to(device)
    if model_name == 'CNN':
        return CNN(num_classes=num_classes).to(device)
    if model_name == 'ResNet18':
        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model.to(device)
    if model_name == 'ResNet50':
        model = tv_models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model.to(device)
    raise ValueError(f'Unknown model: {model_name}')
