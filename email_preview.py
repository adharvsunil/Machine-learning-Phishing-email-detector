import pandas as pd

# Loads the dataset from the file
df = pd.read_csv("emails.csv")

# Cleaning up the excel: drop rows with missing email text
df = df.dropna(subset=["Email Text"])

# Rename columns for easier access
df = df.rename(columns={"Email Text": "text", "Email Type": "label"})

# Show first 5 emails
print("Sample emails:\n")
print(df.head())

# Show counts of phishing vs safe
print("\nEmail type counts:")
print(df["label"].value_counts())
