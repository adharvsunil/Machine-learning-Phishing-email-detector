import joblib 

model = joblib.load("phishing_model.pkl") 
vectorizer = joblib.load("tfidf_vectorizer.pkl") 

email = [""" 
     Subject: Action required: Update your parent portal account

Dear parent/guardian,

Due to a recent system update, your Parent Portal account requires immediate verification. Please log in using the link below to confirm your details and avoid account suspension:

[Update parent portal account]

We appreciate your cooperation.

Thank you,

Student Information System
School District Support Team


"""] 
email_tfidf = vectorizer.transform(email) 
prediction = model.predict(email_tfidf) 
print("Phishing" if prediction[0] == 1 else "Safe")