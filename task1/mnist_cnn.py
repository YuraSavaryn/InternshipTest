import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, classification_report
import numpy as np

from mnist_interface import MnistClassifierInterface

class MnistCNN(nn.Module, MnistClassifierInterface):
    def __init__(self, conv1_out, conv2_out, hidden_size, output_size=10):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1, conv1_out, kernel_size=3),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            nn.Conv2d(conv1_out, conv2_out, kernel_size=3),
            nn.LeakyReLU(0.1),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(conv2_out * 5 * 5, hidden_size),
            nn.LeakyReLU(0.1),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x):
        x = self.model(x)
        return x

    def train_model(self, train_dataset):
        train_loader = DataLoader(train_dataset, batch_size=512, shuffle=True)
        optimizer = optim.Adam(self.parameters(), lr=0.001, weight_decay=0.001)
        loss_func = nn.CrossEntropyLoss()

        epochs = 10
        self.train()
        for epoch in range(epochs):
            loss_epoch = 0
            for x_batch, y_batch in train_loader:
                optimizer.zero_grad()

                y_predict = self(x_batch)
                loss = loss_func(y_predict, y_batch)
                loss_epoch += loss.item()

                loss.backward()
                optimizer.step()
            print(f"Epoch: {epoch + 1}/{epochs} | Loss: {loss_epoch:.3f}")

    def predict(self, test_dataset):
        test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)

        all_predictions = []
        all_targets = []

        self.eval()
        with torch.no_grad():
            for x_batch, y_batch in test_loader:
                y_predict = self(x_batch)
                y_predict = torch.argmax(y_predict, dim=1)
                all_predictions.extend(y_predict.cpu().numpy())
                all_targets.extend(y_batch.cpu().numpy())

        f1 = f1_score(all_targets, all_predictions, average='weighted')
        report = classification_report(all_targets, all_predictions)

        print("Test predictions:")
        print(f"weighted f1-score: {f1:.4f}")
        print("\nClassification Report:\n")
        print(report)

        return np.array(all_predictions)