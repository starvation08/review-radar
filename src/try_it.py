from src.aspects import tag
from src.predict import predict

review = "The case fits perfectly but it cracked in a week. Price was fine."
for aspect, sentence in tag(review):
    print(aspect, "|", sentence, "|", predict([sentence])[0])