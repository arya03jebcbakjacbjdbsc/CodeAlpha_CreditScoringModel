import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("../data/german_credit_data.csv")

# Remove unnecessary column
df.drop("Unnamed: 0", axis=1, inplace=True)

# Fill missing values
df.fillna("Unknown", inplace=True)

# ==========================
# Encode Categorical Columns
# ==========================
encoder = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = encoder.fit_transform(df[col])

# ==========================
# Features and Target
# ==========================
X = df.drop("Risk", axis=1)
y = df["Risk"]

# ==========================
# Train-Test Split
# ==========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ==========================
# Train Model
# ==========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# ==========================
# Predictions
# ==========================
y_pred = model.predict(X_test)

# ==========================
# Evaluation Metrics
# ==========================
print("\nModel Performance")
print("-" * 30)

print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")

# ==========================
# Confusion Matrix
# ==========================
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

# ==========================
# Save Confusion Matrix Image
# ==========================
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Credit Scoring Model - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("../screenshots/confusion_matrix.png")

print("\nConfusion Matrix saved to screenshots/confusion_matrix.png")

plt.show()

# ==========================
# Save Trained Model
# ==========================
joblib.dump(
    model,
    "../models/credit_model.pkl"
)

print("Model saved to models/credit_model.pkl")