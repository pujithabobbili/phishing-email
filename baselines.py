import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    print(f"\nTraining {model_name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"{model_name} Results:")
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1:        {f1:.4f}")
    
    return {
        'Model': model_name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1': f1
    }

def main():
    print("Loading data...")
    df = pd.read_csv('data/emails.csv')
    
    print(f"Total samples: {len(df)}")
    print(f"Class distribution: Ham={sum(df['label']==0)}, Spam={sum(df['label']==1)}")
    
    X = df['text']
    y = df['label']
    
    print("\nSplitting data (80/20, stratified, random_state=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    print("\nVectorizing text with TF-IDF (max_features=10000)...")
    vectorizer = TfidfVectorizer(max_features=10000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"Feature matrix shape: {X_train_tfidf.shape}")
    
    print("\n" + "="*60)
    print("TRAINING CLASSICAL MODELS")
    print("="*60)
    
    results = []
    
    models = [
        (LogisticRegression(max_iter=1000, random_state=42), "Logistic Regression"),
        (LinearSVC(random_state=42), "SVM (Linear)"),
        (RandomForestClassifier(n_estimators=100, random_state=42), "Random Forest"),
        (GradientBoostingClassifier(n_estimators=100, random_state=42), "Gradient Boosting")
    ]
    
    for model, name in models:
        result = evaluate_model(model, X_train_tfidf, X_test_tfidf, y_train, y_test, name)
        results.append(result)
    
    results_df = pd.DataFrame(results)
    
    os.makedirs('results', exist_ok=True)
    results_df.to_csv('results/classical_results.csv', index=False)
    
    print("\n" + "="*60)
    print("CLASSICAL MODELS SUMMARY")
    print("="*60)
    print(results_df.to_string(index=False))
    print("\nResults saved to: results/classical_results.csv")
    print("="*60)

if __name__ == "__main__":
    main()
