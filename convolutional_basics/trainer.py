import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import json
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt


def run_epoch(
    model, data_loader, criterion, optimizer=None, device="cpu", is_test=False
):
    if is_test:
        model.eval()
    else:
        model.train()

    total_loss = 0
    correct = 0
    total = 0

    for batch_idx, (data, target) in enumerate(tqdm(data_loader)):
        data, target = data.to(device), target.to(device)

        if not is_test and optimizer is not None:
            optimizer.zero_grad()

        output = model(data)
        loss = criterion(output, target)

        if not is_test and optimizer is not None:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

        # cm = confusion_matrix(target, pred)
        # disp = ConfusionMatrixDisplay(confusion_matrix=cm)
        # disp.plot(cmap=str(plt.cm.Blues), xticks_rotation="vertical")
        # plt.title("Confusion Matrix")
        # plt.show()

    with open("grad2_2.json", "a", encoding="utf-8") as file:
        all_data = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                all_data[name] = (
                    {"shape": param.grad.shape},
                    {"norm": param.grad.norm().item()},
                    {"mean": param.grad.mean().item()},
                    {"std": param.grad.std().item()},
                )
        json.dump(all_data, file, ensure_ascii=False, indent=4)

    return total_loss / len(data_loader), correct / total


def train_model(model, train_loader, test_loader, epochs=10, lr=0.001, device="cpu"):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    train_losses, train_accs = [], []
    test_losses, test_accs = [], []

    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, is_test=False
        )
        test_loss, test_acc = run_epoch(
            model, test_loader, criterion, None, device, is_test=True
        )

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        test_losses.append(test_loss)
        test_accs.append(test_acc)

        print(f"Epoch {epoch + 1}/{epochs}:")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        print("-" * 50)

    return {
        "train_losses": train_losses,
        "train_accs": train_accs,
        "test_losses": test_losses,
        "test_accs": test_accs,
    }
