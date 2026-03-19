from mnist_interface import MnistClassifierInterface

class MnistClassifier():
    def __init__(self, model: MnistClassifierInterface):
        self.set_model(model)

    def set_model(self, model: MnistClassifierInterface):
        self.model = model

    def train(self, train_dataset):
        self.model.train_model(train_dataset)

    def predict(self, test_dataset):
        return self.model.predict(test_dataset)