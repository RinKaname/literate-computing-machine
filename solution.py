import numpy as np
import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def extract_sentences(text):
    parts = re.split(r'\[S\d+\]', text)
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences

def main():
    test_data = np.load('test.npz')
    ids = test_data['ids']
    texts = test_data['input_str']

    predictions = []

    for i, text in enumerate(texts):
        sents = extract_sentences(text)
        if len(sents) == 0:
            predictions.append(0)
            continue

        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1,2))
        try:
            X = vectorizer.fit_transform(sents)
        except ValueError:
            predictions.append(0)
            continue

        sims = cosine_similarity(X)

        scores = []
        for j in range(len(sents)):
            other_sims = np.delete(sims[j], j)
            scores.append(np.mean(other_sims))

        pred = np.argmin(scores)
        predictions.append(pred)

    df = pd.DataFrame({
        'id': ids,
        'prediction': predictions
    })

    df.to_csv('submission.csv', index=False)
    print("Saved submission to submission.csv")

if __name__ == "__main__":
    main()
