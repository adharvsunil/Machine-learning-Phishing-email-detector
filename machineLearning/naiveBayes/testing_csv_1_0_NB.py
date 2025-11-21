import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# --- Load model and vectorizer ---
model = joblib.load("phishing_nb_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

# --- Load dataset ---
df = pd.read_csv("emails.csv")  

# --- Standardize column names ---
df = df.rename(columns={"Email Text": "text", "Email Type": "actual_num"})

# --- Drop missing text ---
df = df.dropna(subset=["text"])

# --- Transform text using the saved TF-IDF vectorizer ---
X_tfidf = vectorizer.transform(df["text"])

# --- Predict ---
df["prediction"] = model.predict(X_tfidf)
df["prediction_label"] = df["prediction"].map({1: "Safe Email", 0: "Phishing Email"})

# --- Optional: create actual labels for display ---
df["actual_label"] = df["actual_num"].map({0: "Safe Email", 1: "Phishing Email"})

# --- Metrics ---
y_true = df["actual_num"].astype(int)
y_pred = df["prediction"]

if len(y_true) == 0:
    print("No valid actual labels found. Check your CSV's 'Email Type' column values.")
else:
    acc = accuracy_score(y_true, y_pred)
    print("\n=== Evaluation Metrics ===")
    print(f"Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Safe", "Phishing"]))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

# --- Save results ---
df.to_csv("predicted_emails.csv", index=False)
print("\nResults saved as 'predicted_emails.csv'")
print("\n=== Sample Predictions (First 10) ===")
print(df[["text", "actual_label", "prediction_label"]].head(10))
