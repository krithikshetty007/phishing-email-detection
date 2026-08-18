import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Sample phishing and safe email dataset
data = {
    "email": [
        "Congratulations! You won a lottery. Click this link to claim your prize.",
        "Your bank account has been suspended. Verify your account immediately.",
        "Urgent! You have won a free gift. Click here now.",
        "Please update your password by clicking this suspicious link.",
        "You have received a payment. Confirm your account details.",
        "Your account will be closed unless you verify your information now.",
        "Congratulations! You have been selected for a cash reward. Click the link.",
        "Urgent security alert! Confirm your bank details immediately.",
        "You won a free iPhone. Enter your personal information to claim it.",
        "Your password has expired. Click here to reset it immediately.",
        "We detected unusual activity. Verify your account using this link.",
        "Claim your exclusive reward now by entering your card details.",
        "Your online banking access is blocked. Verify your identity immediately.",
        "You have won a special prize. Click the link to receive it.",
        "Important! Confirm your login information to avoid account suspension.",

        "Meeting is scheduled for tomorrow at 10 AM.",
        "Please find the project report attached.",
        "Thank you for your email. I will respond shortly.",
        "Your order has been shipped and will arrive tomorrow.",
        "The team meeting has been moved to 3 PM.",
        "Please review the attached presentation before the meeting.",
        "Your appointment is confirmed for Monday morning.",
        "Thank you for submitting the assignment.",
        "The monthly team meeting will be held next Friday.",
        "Your invoice is attached for your records.",
        "Please find the meeting notes attached.",
        "The project deadline has been extended until Friday.",
        "Your application has been received successfully.",
        "We will discuss the project updates during tomorrow's meeting.",
        "Thank you for your order. Your package is being processed."
    ],
    "label": [
        "Phishing", "Phishing", "Phishing", "Phishing", "Phishing",
        "Phishing", "Phishing", "Phishing", "Phishing", "Phishing",
        "Phishing", "Phishing", "Phishing", "Phishing", "Phishing",

        "Safe", "Safe", "Safe", "Safe", "Safe",
        "Safe", "Safe", "Safe", "Safe", "Safe",
        "Safe", "Safe", "Safe", "Safe", "Safe"
    ]
}

df = pd.DataFrame(data)

# Convert text into numerical features
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Train machine learning model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Phishing Email Detection Model")
print("--------------------------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=["Safe", "Phishing"])

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Display confusion matrix
plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()
plt.show()

# Test new emails
test_emails = [
    "Congratulations! Click this link to claim your free prize.",
    "Hi, please find the meeting notes attached."
]

test_features = vectorizer.transform(test_emails)
predictions = model.predict(test_features)

print("\nNew Email Predictions:")
for email, prediction in zip(test_emails, predictions):
    print("\nEmail:", email)
    print("Prediction:", prediction)