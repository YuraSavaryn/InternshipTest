from transformers import pipeline

ner_model = pipeline("ner", model="Sava777/animal-ner-distilbert", aggregation_strategy="simple")
# use it, if you have a cv_model on your pc
#ner_model = pipeline("ner", model="./ner_model", aggregation_strategy="simple")

def get_animals_from_text(text):
    results = ner_model(text)
    # Extract only the names of animals and convert them into set (унікальні значення)
    found_animals = {res['word'].lower() for res in results if res['entity_group'] == 'ANIMAL'}
    return found_animals

if __name__ == "__main__":
    text = input("Enter a text: ")
    animals_in_text = get_animals_from_text(text)
    print(animals_in_text)