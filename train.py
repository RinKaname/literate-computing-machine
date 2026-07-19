import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader, TensorDataset
import random
import os
import gc

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def main():
    set_seed()

    # Load data
    train_data = np.load('train.npz')
    texts = train_data['input_str']
    targets = train_data['target_str'].astype(int)

    model_name = 'microsoft/deberta-v3-small'
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Add special tokens for sentence boundaries
    special_tokens_dict = {'additional_special_tokens': [f'[S{i}]' for i in range(8)]}
    num_added_toks = tokenizer.add_special_tokens(special_tokens_dict)

    print("Tokenizing data...")
    train_encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=512, return_tensors='pt')
    train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(targets))
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=8, ignore_mismatched_sizes=True)
    model.resize_token_embeddings(len(tokenizer))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    epochs = 3
    print("Starting training...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in train_loader:
            input_ids, attention_mask, labels = [b.to(device) for b in batch]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        print(f"Epoch {epoch+1} Loss: {total_loss/len(train_loader):.4f}")

    print("Saving model...")
    model.save_pretrained('./fine_tuned_model')
    tokenizer.save_pretrained('./fine_tuned_model')
    print("Training complete! Model saved to ./fine_tuned_model")

if __name__ == "__main__":
    main()
