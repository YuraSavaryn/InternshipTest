from torchvision import datasets, transforms

from mnist_random_forest import MnistRandomForest
from mnist_neural_network import MnistNeuralNetwork
from mnist_cnn import MnistCNN
from mnist_classifier import MnistClassifier

transform = transforms.Compose([transforms.ToTensor()])

train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

rf = MnistRandomForest()
nn = MnistNeuralNetwork(28*28, 128, 10)
cnn = MnistCNN(32, 64, 100, 10)


print("Random Forest")
classifier = MnistClassifier(model=rf)
classifier.train(train_dataset)
classifier.predict(test_dataset)

print("Neural Network")
classifier.set_model(model=nn)
classifier.train(train_dataset)
classifier.predict(test_dataset)

print("CNN")
classifier.set_model(model=cnn)
classifier.train(train_dataset)
classifier.predict(test_dataset)