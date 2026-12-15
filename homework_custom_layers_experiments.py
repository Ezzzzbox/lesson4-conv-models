import torch
from convolutional_basics import datasets, models, trainer, utils
from sklearn.neural_network import MLPClassifier
import json
import torch.nn as nn


device = torch.device("mps" if torch.mps.is_available() else "cpu")
print(f"Using device: {device}")

# train_loader, test_loader = datasets.get_mnist_loaders(batch_size=64)
train_loader, test_loader = datasets.get_cifar_loaders(batch_size=64)


all = models.MYCNN3_all(input_channels=3, num_classes=10).to(device)

print(f"all parameters: {utils.count_parameters(all)}")

print("Training all...")
all_history = trainer.train_model(
    all, train_loader, test_loader, epochs=50, device=str(device)
)


all_data = [
    {"4": all_history},
]
with open("all.json", "a", encoding="utf-8") as file:
    json.dump(all_data, file, ensure_ascii=False, indent=4)


# utils.compare_models(simple_history, residual_history)
