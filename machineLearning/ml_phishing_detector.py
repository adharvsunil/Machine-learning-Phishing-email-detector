import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv("emails.csv")

# 2. Clean up column names
df = df.rename(columns={"Email Text": "text", "Email Type": "label"})

# 3. Convert labels (Safe = 0, Phishing = 1)
df['label_num'] = df['label'].map({'Safe Email': 0, 'Phishing Email': 1})

# 4. Features (X) and Labels (y)
X = df['text']
y = df['label_num']

# 5. Train/test split (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))
