import os

dataset_dir = os.path.join(os.getcwd(), "datasets\\alessiocorrado99\\animals10\\versions\\2\\raw-img")

animal_classes = [
    "dog", "horse", "elephant", "butterfly", "chicken",
    "cat", "cow", "sheep", "squirrel", "spider"
]

translated_classes = {
    "dog": "cane",
    "horse": "cavallo",
    "elephant": "elefante",
    "butterfly": "farfalla",
    "chicken": "gallina",
    "cat": "gatto",
    "cow": "mucca",
    "sheep": "pecora",
    "squirrel": "scoiattolo",
    "spider": "ragno"
}