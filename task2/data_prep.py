import os
import kagglehub
import random
import json

from config import animal_classes

#downloading dataset for computer vision
os.environ["KAGGLEHUB_CACHE"] = os.getcwd()

path = kagglehub.dataset_download("alessiocorrado99/animals10")
print(path)

#generate dataset for ner
positive_templates = [
    "I can see a [ANIMAL] and a [ANIMAL] in this picture.",
    "Look! There is a [ANIMAL] standing next to the tree.",
    "This image shows a beautiful [ANIMAL] and maybe a [ANIMAL] in the wild.",
    "A large [ANIMAL] is moving slowly, while a [ANIMAL] is running.",
    "Is that a [ANIMAL] or a [ANIMAL] hiding behind the fence?",
    "The photographer captured a [ANIMAL] near the forest.",
    "I spotted a small [ANIMAL] on the grass today.",
    "In this photo, the [ANIMAL] looks very calm.",
    "Wow, look at that [ANIMAL]!",
    "The [ANIMAL] is sitting right in the middle, but I also see a [ANIMAL].",
    "Although it's blurry, I think I see a [ANIMAL].",
    "The [ANIMAL] is sitting right in the middle of the frame.",
    "We found a [ANIMAL] while walking through the farm.",
]

negative_templates = [
    "This is a beautiful landscape with mountains.",
    "I like the colors of the sunset in this shot.",
    "There is nothing interesting in this blurry photo.",
    "The car is driving down the empty street.",
    "Look at the blue sky and white clouds.",
    "This picture was taken in a big city during the night.",
    "I can see some flowers and green grass here.",
    "Is there anyone in the house?",
    "The weather is very cold today.",
    "A person is walking alone in the park."
]


def generate_ner_data(num_samples=1000):
    data = []

    for _ in range(num_samples):
        is_positive = random.random() < 0.9
        if is_positive:
            template = random.choice(positive_templates)
            sentence = template
            while "[ANIMAL]" in sentence:
                sentence = sentence.replace("[ANIMAL]", random.choice(animal_classes), 1)
        else:
            sentence = random.choice(negative_templates)

        tokens = sentence.replace(".", " .").replace("!", " !").replace("?", " ?").replace(",", " ,").split()
        labels = []
        for token in tokens:
            clean_token = token.lower().strip(".,!?")
            if clean_token in animal_classes:
                labels.append("B-ANIMAL")
            else:
                labels.append("O")

        data.append({"tokens": tokens, "ner_tags": labels})

    return data


num_samples = 1200
dataset = generate_ner_data(num_samples)

with open('animal_ner_dataset.jsonl', 'w') as f:
    for entry in dataset:
        f.write(json.dumps(entry) + '\n')

print(f"Dataset generated with {num_samples} samples. The file 'animal_ner_dataset.jsonl' is ready")
print("Example:", dataset[0])