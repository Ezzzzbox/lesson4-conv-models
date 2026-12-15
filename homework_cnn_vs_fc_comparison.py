import torch
from convolutional_basics import datasets, models, trainer, utils
from sklearn.neural_network import MLPClassifier
import json
import torch.nn as nn


device = torch.device("mps" if torch.mps.is_available() else "cpu")
print(f"Using device: {device}")

# train_loader, test_loader = datasets.get_mnist_loaders(batch_size=64)
train_loader, test_loader = datasets.get_cifar_loaders(batch_size=64)

mpl = nn.Sequential(
    nn.Flatten(),
    nn.Linear(3072, 512),
    nn.ReLU(),
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 10),  # выход 10 классов
).to(device)
simple_cnn = models.SimpleCNN(input_channels=1, num_classes=10).to(device)
simple_cnn3 = models.SimpleCNN(input_channels=1, num_classes=10).to(device)
simple_cnn5 = models.SimpleCNN5(input_channels=1, num_classes=10).to(device)
simple_cnn7 = models.SimpleCNN7(input_channels=1, num_classes=10).to(device)
simple_cnn1_3 = models.SimpleCNN1_3(input_channels=1, num_classes=10).to(device)
residual_cnn = models.CNNWithResidual(input_channels=3, num_classes=10).to(device)
cifar_cnn = models.CIFARCNN(num_classes=10).to(device)
norm_cnn = models.MYCNN(input_channels=3, num_classes=10).to(device)
norm2_cnn = models.MYCNN2(input_channels=3, num_classes=10).to(device)

# print(f"Simple CNN parameters: {utils.count_parameters(simple_cnn)}")
print(f"Residual CNN parameters: {utils.count_parameters(norm_cnn)}")

# print("Training Simple CNN...")
# simple_history = trainer.train_model(
#     simple_cnn, train_loader, test_loader, epochs=5, device=str(device)
# )

print("Training Norm2 CNN...")
norm2_history = trainer.train_model(
    norm2_cnn, train_loader, test_loader, epochs=50, device=str(device)
)

# print("Training Norm CNN...")
# norm_history = trainer.train_model(
#     norm_cnn, train_loader, test_loader, epochs=50, device=str(device)
# )

all_data = [{"simlpe": norm2_history}]
with open("core_diff.json", "a", encoding="utf-8") as file:
    json.dump(all_data, file, ensure_ascii=False, indent=4)


# utils.compare_models(simple_history, residual_history)
