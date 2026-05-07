import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

class EmailDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)

def evaluate(model, dataloader, device):
    model.eval()
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(true_labels, predictions)
    precision = precision_score(true_labels, predictions, average='weighted')
    recall = recall_score(true_labels, predictions, average='weighted')
    f1 = f1_score(true_labels, predictions, average='weighted')
    
    return accuracy, precision, recall, f1

def main():
    print("="*60)
    print("DISTILBERT FINE-TUNING")
    print("="*60)
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"\nUsing device: MPS (Apple Silicon)")
    else:
        device = torch.device("cpu")
        print(f"\nUsing device: CPU")
    
    print("\nLoading data...")
    df = pd.read_csv('data/emails.csv')
    
    X = df['text'].tolist()
    y = df['label'].tolist()
    
    print(f"Total samples: {len(df)}")
    print(f"Class distribution: Ham={sum(1 for label in y if label == 0)}, Spam={sum(1 for label in y if label == 1)}")
    
    print("\nSplitting data (80/20, stratified, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    print("\nLoading DistilBERT tokenizer and model...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = DistilBertForSequenceClassification.from_pretrained(
        'distilbert-base-uncased',
        num_labels=2
    )
    model.to(device)
    
    print("\nCreating datasets and dataloaders...")
    train_dataset = EmailDataset(X_train, y_train, tokenizer, max_length=256)
    test_dataset = EmailDataset(X_test, y_test, tokenizer, max_length=256)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    optimizer = AdamW(model.parameters(), lr=2e-5)
    
    print("\nTraining configuration:")
    print(f"  Epochs: 3")
    print(f"  Batch size: 16")
    print(f"  Learning rate: 2e-5")
    print(f"  Max length: 256")
    
    print("\n" + "="*60)
    print("TRAINING")
    print("="*60)
    
    for epoch in range(3):
        print(f"\nEpoch {epoch + 1}/3")
        train_loss = train_epoch(model, train_loader, optimizer, device)
        print(f"Average training loss: {train_loss:.4f}")
    
    print("\n" + "="*60)
    print("EVALUATION")
    print("="*60)
    
    accuracy, precision, recall, f1 = evaluate(model, test_loader, device)
    
    print(f"\nDistilBERT Results:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    
    results_df = pd.DataFrame([{
        'Model': 'DistilBERT',
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }])
    
    os.makedirs('results', exist_ok=True)
    results_df.to_csv('results/distilbert_results.csv', index=False)
    
    print(f"\nResults saved to: results/distilbert_results.csv")
    print("="*60)

if __name__ == "__main__":
    main()
