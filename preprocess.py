import os
import email
import pandas as pd
from email import policy
from email.parser import BytesParser

def extract_email_body(file_path):
    try:
        with open(file_path, 'rb') as f:
            msg = BytesParser(policy=policy.default).parse(f)
        
        body = ""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    try:
                        body += part.get_payload(decode=True).decode('utf-8', errors='ignore')
                    except:
                        pass
        else:
            try:
                body = msg.get_payload(decode=True).decode('utf-8', errors='ignore')
            except:
                body = str(msg.get_payload())
        
        return body.strip()
    except Exception as e:
        return ""

def process_emails(folder_path, label):
    emails = []
    labels = []
    
    if not os.path.exists(folder_path):
        print(f"Warning: {folder_path} does not exist")
        return emails, labels
    
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
    
    for filename in files:
        if filename.startswith('.'):
            continue
        
        file_path = os.path.join(folder_path, filename)
        body = extract_email_body(file_path)
        
        if body:
            emails.append(body)
            labels.append(label)
    
    return emails, labels

def main():
    print("Starting email preprocessing...")
    
    all_emails = []
    all_labels = []
    
    print("\nProcessing easy_ham...")
    emails, labels = process_emails('data/easy_ham', 0)
    all_emails.extend(emails)
    all_labels.extend(labels)
    print(f"Processed {len(emails)} easy_ham emails")
    
    print("\nProcessing hard_ham...")
    emails, labels = process_emails('data/hard_ham', 0)
    all_emails.extend(emails)
    all_labels.extend(labels)
    print(f"Processed {len(emails)} hard_ham emails")
    
    print("\nProcessing spam...")
    emails, labels = process_emails('data/spam', 1)
    all_emails.extend(emails)
    all_labels.extend(labels)
    print(f"Processed {len(emails)} spam emails")
    
    df = pd.DataFrame({
        'text': all_emails,
        'label': all_labels
    })
    
    df = df[df['text'].str.len() > 0]
    
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/emails.csv', index=False)
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETE")
    print("="*50)
    print(f"\nTotal samples: {len(df)}")
    print(f"\nClass distribution:")
    print(f"  Ham (0): {(df['label'] == 0).sum()} ({(df['label'] == 0).sum() / len(df) * 100:.1f}%)")
    print(f"  Spam (1): {(df['label'] == 1).sum()} ({(df['label'] == 1).sum() / len(df) * 100:.1f}%)")
    print(f"\nSaved to: data/emails.csv")
    print("="*50)

if __name__ == "__main__":
    main()
