import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, random_split
import torch.optim as optim

from config import dataset_dir

os.environ["TORCH_HOME"] = os.getcwd()

# data preparation
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(root=dataset_dir, transform=transform)

train_size = int(0.7 * len(dataset))
validation_size = int(0.1 * len(dataset))
test_size = len(dataset) - (train_size + validation_size)

generator = torch.Generator().manual_seed(1)
train_dataset, validation_dataset, test_dataset = random_split(dataset, [train_size, validation_size, test_size],
                                                               generator=generator)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
validation_loader = DataLoader(validation_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print(f"Images in dataset: {len(dataset)}")
print(f"Класи: {dataset.classes}")

# cv_model adjustment
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

for param in model.parameters():
    param.requires_grad = False

num_neurons = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_neurons, 10)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.classifier[1].parameters(), lr=0.001, weight_decay=0.001)


print("Start training")
epochs = 5
for epoch in range(epochs):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    train_acc = 100 * correct / total
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {running_loss / len(train_loader):.4f} | Acc: {train_acc:.2f}%")

    model.eval()
    with torch.no_grad():
        test_correct = 0
        test_total = 0
        for inputs, labels in validation_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()

        print(f"Validation accuracy: {100 * test_correct / test_total:.2f}%")


model.eval()
with torch.no_grad():
    test_correct = 0
    test_total = 0
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = model(inputs)
        _, predicted = outputs.max(1)
        test_total += labels.size(0)
        test_correct += predicted.eq(labels).sum().item()

    print(f"Test accuracy: {100 * test_correct / test_total:.2f}%")
print("End training")

# saving cv_model
# last training efficientnetb0 - 95.78%
torch.save(model.state_dict(), 'cv_model/animals_efficientnetb0_1.pth')