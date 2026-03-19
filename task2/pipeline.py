import os
import random

from inference_ner import get_animals_from_text
from inference_cv import inference_cv, loaded_model
from config import animal_classes, dataset_dir, translated_classes


def pipeline(file_path, text) -> bool:
    animal_predict = inference_cv(file_path, loaded_model)
    animals = get_animals_from_text(text)
    print(f"Detected animals in text: {animals}")
    if animal_predict in animals:
        return True
    return False

if __name__ == "__main__":
    print("ML Pipeline\n")

    print("Animal photos")
    for i in range(len(animal_classes)):
        print(f"{i} - {animal_classes[i]}")

    class_number = int(input("Please, choose the number of the class: "))
    class_path = os.path.join(dataset_dir, translated_classes[animal_classes[class_number]])
    file_name = random.choice(os.listdir(class_path))
    file_path = os.path.join(class_path, file_name)

    print('\nEnter, what do you see on the picture')
    print("Examples of inputs:")
    print("- I think I see a dog, but maybe it is a sheep.")
    text = input("Input: ")

    result = pipeline(file_path, text)
    if result:
        print(f"Correct! The animal is {animal_classes[class_number]}")
    else:
        print(f"Not quite. Correct animal is {animal_classes[class_number]}")
    print(f"\nImage path: {file_path}")