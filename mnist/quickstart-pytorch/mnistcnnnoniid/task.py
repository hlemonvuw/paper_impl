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
import json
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

history_file = "training_history.json"

history = {
    "train_loss": [],
    "train_acc": [],
    "test_loss": [],
    "test_acc": []
}

def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["image"] = [pytorch_transforms(img) for img in batch["image"]]
    return batch


def load_data(partition_id: int, num_partitions: int, batch_size: int, device):
    """Load partition MNIST data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        # partitioner = PathologicalPartitioner(num_partitions=200, partition_by="label", class_assignment_mode="deterministic", num_classes_per_partition=2)
        
        partitioner = ShardPartitioner(num_partitions=200, partition_by="label",
                                       shuffle=True, keep_incomplete_shard=True, shard_size=300)
        fds = FederatedDataset(
            dataset="ylecun/mnist",
            partitioners={"train": partitioner},
        )
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
   
    # breakpoint()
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


def save_incremental_history(updated_history, filename="training_history.json"):
    
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            if f is not None:
                combine_history = json.load(f)
            else:
                print("history file empty.")
            f.close()
    else:
        combine_history = {key: [] for key in updated_history.keys()}
    
    for key in updated_history:
        if key in combine_history:
            combine_history[key].extend(updated_history[key])
        else:
            combine_history[key] = updated_history[key]
    
    # close and re-open for writing
    try:
        with open(filename, 'w') as f:
            json.dump(combine_history, f, indent=4)
            f.close()
    except Exception as ex:
        print("Failed to write metric history to file.")


def train(net, trainloader, epochs, lr, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    print(f"Starting training on {device}...")
    criterion = torch.nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=0.9)
    net.train()
    running_loss = 0.0
    total, correct = 0, 0
    for _ in range(epochs):
        for batch in trainloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            # train on nn_model
            outputs = net(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # stats
            running_loss += loss.item() * images.size(0)
            total += labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * (correct / total)
    avg_trainloss = running_loss / (epochs * len(trainloader))

    print(f"DEBUG: Dictionary content before saving: {history}")
    history["train_loss"].append(avg_trainloss)
    history["train_acc"].append(accuracy)

    # saving to file is best practice as we could stop training at 50 rounds and fail
    save_incremental_history(history, filename='training_history.json')

    return avg_trainloss


def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    net.eval()
    criterion = torch.nn.CrossEntropyLoss()
    eval_correct = 0
    loss = 0.0
    with torch.no_grad():
        for batch in testloader:
            images = batch["image"].to(device)
            labels = batch["label"].to(device)
            outputs = net(images)
            loss += criterion(outputs, labels).item()
            _, predicted = torch.max(outputs.data, 1)
            eval_correct += (predicted == labels).sum().item()

    eval_correct  /= len(testloader.dataset)
    loss /= len(testloader)

    history["test_loss"].append(eval_correct)
    history["test_acc"].append(loss)

    save_incremental_history(history, filename='training_history.json')

    return loss, eval_correct

def imshow(img) -> None:
    """
    Show an image in matplotlib plot
    :param: img - the PIL png image to show
    """
    img = img / 2 + 0.5
    npimg = img.numpy()
    plt.imshow(np.transpose(a=npimg, axes=(1,2,0)))
    plt.show()