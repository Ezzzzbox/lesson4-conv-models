import torch
from convolutional_basics import datasets, models, trainer, utils
from sklearn.neural_network import MLPClassifier
import json
import torch.nn as nn


device = torch.device("mps" if torch.mps.is_available() else "cpu")
print(f"Using device: {device}")

# train_loader, test_loader = datasets.get_mnist_loaders(batch_size=64)
train_loader, test_loader = datasets.get_cifar_loaders(batch_size=64)

simple_cnn3 = models.SimpleCNN(input_channels=3, num_classes=10).to(device)
simple_cnn5 = models.SimpleCNN5(input_channels=3, num_classes=10).to(device)
simple_cnn7 = models.SimpleCNN7(input_channels=3, num_classes=10).to(device)
simple_cnn1_3 = models.SimpleCNN1_3(input_channels=3, num_classes=10).to(device)
cnn_2layers = models.SimpleCNN(input_channels=3, num_classes=10).to(device)
cnn_4layers = models.SimpleCNN4Layers(input_channels=3, num_classes=10).to(device)
cnn_6layers = models.SimpleCNN6Layers(input_channels=3, num_classes=10).to(device)
residual = models.CNNWithResidual(input_channels=3, num_classes=10).to(device)

# print(f"Simple CNN parameters: {utils.count_parameters(simple_cnn)}")
print(f"CNN3 parameters: {utils.count_parameters(simple_cnn3)}")
print(f"CNN5 parameters: {utils.count_parameters(simple_cnn5)}")
print(f"CNN7 parameters: {utils.count_parameters(simple_cnn7)}")
print(f"CNN1_3 parameters: {utils.count_parameters(simple_cnn1_3)}")

# print("Training Simple CNN3...")
# cnn3_history = trainer.train_model(
#     simple_cnn3, train_loader, test_loader, epochs=20, device=str(device)
# )
#
# print("Training Simple CNN5...")
# cnn5_history = trainer.train_model(
#     simple_cnn5, train_loader, test_loader, epochs=20, device=str(device)
# )
#
# print("Training Simple CNN7...")
# cnn7_history = trainer.train_model(
#     simple_cnn7, train_loader, test_loader, epochs=20, device=str(device)
# )
#
# print("Training Simple CNN1_3...")
# cnn1_3_history = trainer.train_model(
#     simple_cnn1_3, train_loader, test_loader, epochs=20, device=str(device)
# )

# print("Training Layers CNN_2...")
# cnn_2layers_history = trainer.train_model(
#     cnn_2layers, train_loader, test_loader, epochs=20, device=str(device)
# )

print("Training Layers CNN_4...")
cnn_4layers_history = trainer.train_model(
    cnn_4layers, train_loader, test_loader, epochs=20, device=str(device)
)

print("Training Layers CNN_6...")
cnn_6layers_history = trainer.train_model(
    cnn_6layers, train_loader, test_loader, epochs=20, device=str(device)
)

# print("Training Layers residual...")
# residual_history = trainer.train_model(
#     residual, train_loader, test_loader, epochs=20, device=str(device)
# )


all_data = [
    # {"2": cnn_2layers_history},
    {"4": cnn_4layers_history},
    {"6": cnn_4layers_history},
    # {"residual": residual_history},
]
with open("depth_comp.json", "a", encoding="utf-8") as file:
    json.dump(all_data, file, ensure_ascii=False, indent=4)


# utils.compare_models(simple_history, residual_history)
