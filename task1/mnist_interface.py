from abc import ABC, abstractmethod

class MnistClassifierInterface(ABC):
    @abstractmethod
    def train_model(self, train_dataset):
        pass

    @abstractmethod
    def predict(self, test_dataset):
        pass