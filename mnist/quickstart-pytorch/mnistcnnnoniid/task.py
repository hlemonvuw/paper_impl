"""pytorchexample: A Flower / PyTorch app."""
import os
# try with dotenv
from dotenv import load_dotenv
load_dotenv()
import ray
# if os.getenv("DEBUG_RAY_WORKERS") == "1":
#     import debugpy
#     debugpy.connect(5678)
#     print("Waiting for debugger to attach on port 5678...")
#     debugpy.wait_for_client() 
#     print(f"Worker {os.getpid*()} debugger attached")

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner, ShardPartitioner, PathologicalPartitioner
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor, v2
import matplotlib as plt
import numpy as np 


class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


fds = None  # Cache FederatedDataset

# pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
pytorch_transforms = v2.Compose([
    v2.Resize((40, 40)),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True)])

def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["image"] = [pytorch_transforms(img) for img in batch["image"]]
    return batch


# def sort_data(train_mnist, device):
#     shard_size = 200
#     #TODO fixme, train_mnist.targets does not exist
#     sorted_indices = torch.argsort(train_mnist.data)
#     train_mnist.data = train_mnist[sorted_indices]
#     train_mnist.targets = train_mnist[sorted_indices]

#     train_mnist.data = train_mnist.to(device)
#     train_mnist.targets = train_mnist.to(device)


#     x_shards = np.array_split(train_mnist.to(device=device), shard_size)
#     y_shards = np.array_split(train_mnist.to(device=device), shard_size)

#     print('Length per shard:', len(train_mnist.data) // len(x_shards))
#     print('Number of shards', len(x_shards))

#     dict_client = dict()
#     num_total_clients = 100

#     shard_len = len(train_mnist.to(device=device)) // len(x_shards)
#     shard_index = [i for i in range(shard_size)]

#     for client_index in range(num_total_clients):
#         selected_shard_index = np.random.choice(a=shard_index, size=2, replace=False)
#         for i in selected_shard_index:
#             dict_client[client_index] = x_shards[i], y_shards[i]

#     print('Number of items in client 33: ', len(dict_client[33]))

def load_data(partition_id: int, num_partitions: int, batch_size: int, device):
    """Load partition MNIST data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = PathologicalPartitioner(num_partitions=200, partition_by="label", class_assignment_mode="deterministic", num_classes_per_partition=2)
        
        # partitioner = ShardPartitioner(num_partitions=200, partition_by="label", num_shards_per_partition=2, 
        #                                shuffle=True, keep_incomplete_shard=True, shard_size=300)
        fds = FederatedDataset(
            dataset="ylecun/mnist",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
   
    breakpoint()
    # Construct dataloaders
    partition_train_test = partition_train_test.with_transform(apply_transforms)

    trainloader = DataLoader(
        partition_train_test["train"], batch_size=batch_size, shuffle=True
    )
    testloader = DataLoader(partition_train_test["test"], batch_size=batch_size)

    return trainloader, testloader


def load_centralized_dataset():
    """Load test set and return dataloader."""
    # Load entire test set
    test_dataset = load_dataset("ylecun/mnist", split="test")
    dataset = test_dataset.with_format("torch").with_transform(apply_transforms)
    return DataLoader(dataset, batch_size=128)


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            optimizer.zero_grad()
            loss = criterion(net(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
    avg_trainloss = running_loss / (epochs * len(trainloader))
    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.CrossEntropyLoss()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy

def imshow(img) -> None:
    """
    Show an image in matplotlib plot
    :param: img - the PIL png image to show
    """
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(a=npimg, axes=(1,2,0)))
    plt.show()