from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, classification_report

from mnist_interface import MnistClassifierInterface

class MnistRandomForest(MnistClassifierInterface):
    def __init__(self):
        self.model = RandomForestClassifier(random_state=1)

    def train_model(self, train_dataset):
        x_train = train_dataset.data.numpy().reshape(-1, 28 * 28)
        y_train = train_dataset.targets.numpy()

        self.model.fit(x_train, y_train)

    def predict(self, test_dataset):
        x_test = test_dataset.data.numpy().reshape(-1, 28 * 28)
        y_test = test_dataset.targets.numpy()

        y_predict = self.model.predict(x_test)
        score = f1_score(y_test, y_predict, average='weighted')
        report = classification_report(y_test, y_predict)

        print("Test predictions:")
        print(f"Weighted f1-score: {score}")
        print("\nClassification Report:\n")
        print(report)

        return y_predict