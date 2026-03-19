# Task 2. Named entity recognition + image classification

This project implements a multi-modal ML pipeline that combines 
Natural Language Processing (NLP)and Computer Vision (CV).
The system extracts animal names from user-provided text using a Transformer-based NER model 
and verifies if the mentioned animal matches the contents of a provided image using a CNN classifier.

## **Project overview**

The pipeline consists of two specialized models working in tandem:

- NER Model: A distilbert-base-uncased transformer fine-tuned to recognize animal entities in text.

- Image Classification Model: An EfficientNet-B0 convolutional neural network trained to classify 
10 different animal species.

- Unified Pipeline: A script that integrates both models to provide a boolean output (True/False) based on whether
the animal detected in the text matches the animal identified in the image.


## **Project Structure**
- eda.ipynb: Jupyter notebook containing exploratory data analysis, class balance visualization, and image dimension analysis.

- data_prep.py: Script for downloading the "Animals-10" dataset from Kaggle and generating synthetic NER training data.

- config.py: Central configuration file for dataset paths and class labels.

- NER Components:

  - train_ner.py: Script for training the DistilBERT model for token classification.

  - inference_ner.py: Module for extracting animal entities from text inputs.

- Image Classification Components:

    - train_cv.py: Script for training the EfficientNet-B0 model using PyTorch.

    - inference_cv.py: Module for processing images and predicting animal classes.

- pipeline.py: The main execution script that links the NLP and CV components.

## **Setup and Installation**

1. Clone the repository
```
git clone https://github.com/YuraSavaryn/InternshipTest.git
cd task2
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

4. Data preparation
```
python data_prep.py
```

5. Model setup

Option 1: Use Pre-trained Models
The system is configured to automatically download pre-trained weights from Hugging Face.

CV Model: By default, inference_cv.py uses hf_hub_download to fetch the model from the Sava777 repository.

NER Model: Ensure you have the ner_model folder with the necessary transformer files 
(or update the path in inference_ner.py to a hosted model).

Note: If you want to use a local .pth file instead, go to inference_cv.py and inference_ner.py
and comment out the Hugging Face download line, then uncomment the local path line.

Option 2: Train Models Locally
```
mkdir cv_model
mkdir ner_model
```

```
python train_cv.py
python train_ner.py
```

6. Run pipeline

Once the models are ready, run the integrated pipeline:

```
python pipeline.py
```

The script will prompt you to select an animal class, choose a random image from the dataset,
and ask you for a text description to verify the match.