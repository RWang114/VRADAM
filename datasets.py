import os
import random
import numpy as np
import torch
from sklearn.datasets import fetch_covtype
from torch.utils.data import TensorDataset
from torchvision import datasets, transforms


def CIFAR10_dataset(subset_size=None, data_dir='./data'):
    os.makedirs(data_dir, exist_ok=True)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    train_set = datasets.CIFAR10(os.path.join(data_dir, 'CIFAR10'), download=True, train=True, transform=transform)
    if subset_size is not None:
        train_set = torch.utils.data.Subset(train_set, list(range(subset_size)))
    test_set = datasets.CIFAR10(os.path.join(data_dir, 'CIFAR10'), download=True, train=False, transform=transform)
    return train_set, test_set


def CIFAR10_Emb_dataset(data_dir='./data'):
    emb_path = os.path.join(data_dir, 'CIFAR_10_Embedding.pt')
    dataset = torch.load(emb_path, weights_only=False)
    return dataset, None


def MNIST_dataset(subset_size=None, data_dir='./data'):
    os.makedirs(data_dir, exist_ok=True)
    train_set = datasets.MNIST(root=data_dir, train=True, transform=transforms.ToTensor(), download=True)
    if subset_size is not None:
        train_set = torch.utils.data.Subset(train_set, list(range(subset_size)))
    test_set = datasets.MNIST(root=data_dir, train=False, transform=transforms.ToTensor(), download=True)
    return train_set, test_set


def CovType_dataset(subset_size=None, data_dir='./data'):
    os.makedirs(data_dir, exist_ok=True)
    feature, target = fetch_covtype(
        data_home=os.path.join(data_dir, 'CovType'),
        download_if_missing=True,
        shuffle=False,
        return_X_y=True,
    )
    for i in range(44):
        one_hot_append = np.ones(581012)
        for j in range(581012):
            if feature[j, i + 10] > 0:
                one_hot_append[j] = 0
        feature = np.insert(feature, 54 + i, one_hot_append, axis=1)

    feature = [feature[i] for i in range(581012)]
    target = [target[i] - 1 for i in range(581012)]

    random.seed(1)
    temp = list(zip(feature, target))
    random.shuffle(temp)
    feature, target = zip(*temp)
    feature, target = list(feature), list(target)

    tensor_x = torch.Tensor(np.array(feature))
    mean = torch.mean(tensor_x, dim=0, keepdim=True)
    std = torch.std(tensor_x, dim=0, keepdim=True)
    tensor_x = (tensor_x - mean) / std
    tensor_y = torch.LongTensor(target)

    train_end = min(500000, subset_size) if subset_size is not None else 500000
    train_set = TensorDataset(tensor_x[0:train_end, :], tensor_y[0:train_end])
    test_set = TensorDataset(tensor_x[500000:-1, :], tensor_y[500000:-1])
    return train_set, test_set


def NI_dataset(data_dir='./data'):
    """NSL-KDD network intrusion dataset (expects pre-processed NI.npz with keys 'X' and 'y')."""
    data = np.load(os.path.join(data_dir, 'NI.npz'))
    tensor_x = torch.Tensor(data['X'])
    tensor_y = torch.LongTensor(data['y'])
    train_set = TensorDataset(tensor_x[0:80000], tensor_y[0:80000])
    test_set = TensorDataset(tensor_x[80000:], tensor_y[80000:])
    return train_set, test_set


def load_dataset_splits(dataset_name, subset_size=None, data_dir='./data'):
    """Return (train_set, test_set, input_dim, num_classes)."""
    if dataset_name == 'CovType':
        train_set, test_set = CovType_dataset(subset_size=subset_size, data_dir=data_dir)
        return train_set, test_set, 98, 7
    if dataset_name == 'MNIST':
        train_set, test_set = MNIST_dataset(subset_size=subset_size, data_dir=data_dir)
        return train_set, test_set, 28 * 28, 10
    if dataset_name in ('NI', 'NSL-KDD'):
        train_set, test_set = NI_dataset(data_dir=data_dir)
        return train_set, test_set, 116, 2
    if dataset_name == 'CIFAR-10':
        train_set, test_set = CIFAR10_dataset(subset_size=subset_size, data_dir=data_dir)
        return train_set, test_set, 3 * 32 * 32, 10
    if dataset_name == 'CIFAR10_Emb':
        train_set, test_set = CIFAR10_Emb_dataset(data_dir=data_dir)
        return train_set, test_set, 1000, 10
    raise ValueError(f'Unknown dataset: {dataset_name}')
