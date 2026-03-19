# Task 1. Image classification + OOP

This project implements a flexible image classification system for the MNIST dataset using the Strategy Design Pattern. 
It allows switching between classical Machine Learning and Deep Learning models through a unified interface.

## **Project overview**
- MnistClassifierInterface: An interface that defines the contract for all models (train_model and predict).
- MnistClassifier (Context): A wrapper class that hides the complexity of specific implementations. 
It takes the algorithm as an input and delegates tasks to the selected model.
- Model Implementations:
    - MnistRandomForest
    - MnistNeuralNetwork:
    - MnistCNN


## **Setup and Installation**

1. Clone the repository
```
git clone https://github.com/YuraSavaryn/InternshipTest.git
cd task1
```

2. Environment setup
```
python -m venv venv
```

On Linux/Mac:
```
source venv/bin/activate
```

On Windows:
```
venv\Scripts\activate
```

3. Install dependencies
```
pip install -r requirements.
```

## **Demonstration & Analysis**

A detailed demonstration, including performance metrics and error analysis, is available in the Jupyter Notebook:
```jupyter notebook demo.ipynb```

