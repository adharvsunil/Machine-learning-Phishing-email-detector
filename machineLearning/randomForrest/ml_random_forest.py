# === ml_random_forest.py ===
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import joblib

# 1. Load dataset
df = pd.read_csv("emails.csv")

# 2. Rename columns
df = df.rename(columns={"Email Text": "text", "Email Type": "label"})

# 3. Drop missing or blank rows
df = df.dropna(subset=["text"])

# 4. Convert labels (Safe = 0, Phishing = 1)
df["label_num"] = df["label"].map({"Safe Email": 0, "Phishing Email": 1})

# 5. Split features and labels
X = df["text"]
y = df["label_num"]

# 6. Train/Test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training examples:", len(X_train))
print("Testing examples:", len(X_test))

# 7. TF-IDF Vectorization
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

# Drop missing text (safety check)
X_train = X_train.dropna()
X_test = X_test.dropna()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("TF-IDF transformation complete!")
print("Training shape:", X_train_tfidf.shape)
print("Testing shape:", X_test_tfidf.shape)

# 8. Train Random Forest model
rf_model = RandomForestClassifier(
    n_estimators=200,      # number of trees
    max_depth=None,        # allow full growth
    random_state=42,
    n_jobs=-1              # use all CPU cores
)
rf_model.fit(X_train_tfidf, y_train)

# 9. Predict
y_pred = rf_model.predict(X_test_tfidf)

# 10. Evaluate performance
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n=== Random Forest Results ===")
print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")
print(f"F1-Score : {f1:.2f}")

print("\nDetailed classification report:")
print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

# 11. Save model and vectorizer
joblib.dump(rf_model, "phishing_rf_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")  # same vectorizer

print("\nModel and vectorizer saved successfully as 'phishing_rf_model.pkl' and 'tfidf_vectorizer.pkl'!")
