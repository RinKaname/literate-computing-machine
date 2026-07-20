import torch
import numpy as np
import pandas as pd
import re
from transformers import AutoTokenizer, AutoModelForNextSentencePrediction
import random
import gc

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def extract_sentences(text):
    parts = re.split(r'\[S\d+\]', text)
    sentences = [p.strip() for p in parts if p.strip()]
    return sentences

def main():
    set_seed()

    test_data = np.load('test.npz')
    ids = test_data['ids']
    texts = test_data['input_str']

    model_name = 'bert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForNextSentencePrediction.from_pretrained(model_name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    model.eval()

    predictions = []

    print(f"Running inference on {len(texts)} samples using BERT NSP Global Context...")

    # Process passages
    batch_size = 1 # We batch pairs inside each passage

    with torch.no_grad():
        for i in range(len(texts)):
            sents = extract_sentences(texts[i])
            if len(sents) == 0:
                predictions.append(0)
                continue

            scores = np.zeros(len(sents))
            pairs = []

            for j in range(len(sents)):
                context = " ".join([sents[k] for k in range(len(sents)) if k != j])
                pairs.append((context, sents[j]))

            # Batch all combinations for this passage
            inputs = tokenizer(pairs, return_tensors='pt', padding=True, truncation=True, max_length=192)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            outputs = model(**inputs)
            is_not_next_scores = outputs.logits[:, 1].cpu().numpy()

            for j in range(len(sents)):
                scores[j] += is_not_next_scores[j]

            pred = np.argmax(scores)
            predictions.append(pred)

            if (i + 1) % 100 == 0:
                print(f"Processed {i+1}/{len(texts)}")
                gc.collect()

    df = pd.DataFrame({
        'id': ids,
        'prediction': predictions
    })

    df.to_csv('submission.csv', index=False)
    print("Saved submission to submission.csv")

if __name__ == "__main__":
    main()
