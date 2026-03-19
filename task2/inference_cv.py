import os
import random
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from huggingface_hub import hf_hub_download

from config import animal_classes, dataset_dir


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

loaded_model = models.efficientnet_b0()
num_neurons = loaded_model.classifier[1].in_features
loaded_model.classifier[1] = nn.Linear(num_neurons, 10)

model_path = hf_hub_download(repo_id="Sava777/animal-classifier-efficientnet", filename="cv_model.pth")
# use it, if you have a cv_model on your pc
# model_path = 'cv_model/animals_efficientnetb0.pth'

state_dict = torch.load(model_path, map_location=torch.device('cpu'))
loaded_model.load_state_dict(state_dict)


def inference_cv(img_path, model):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(img_path).convert('RGB')

    input_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
        _, predicted = torch.max(outputs, 1)

    en_name = animal_classes[predicted.item()]
    print(f"Prediction result: {en_name}")

    return en_name


if __name__ == "__main__":
    class_name = random.choice(os.listdir(dataset_dir))
    class_dir = os.path.join(dataset_dir, class_name)
    file_name = random.choice(os.listdir(class_dir))
    sample_path = os.path.join(class_dir, file_name)

    inference_cv(sample_path, loaded_model)
    print(f"Path to the file: {sample_path}")
