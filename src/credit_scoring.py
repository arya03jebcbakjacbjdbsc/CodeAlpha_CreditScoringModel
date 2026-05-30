import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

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

# Remove index column if present
if "Unnamed: 0" in df.columns:
    df.drop("Unnamed: 0", axis=1, inplace=True)

# Fill missing values
df.fillna("Unknown", inplace=True)

# ==========================
# Convert ALL text columns
# ==========================
df = pd.get_dummies(df, drop_first=True)

print("\nDataset Shape After Encoding:")
print(df.shape)

# ==========================
# Target Column
# ==========================
risk_columns = [col for col in df.columns if col.startswith("Risk_")]

if len(risk_columns) == 0:
    raise Exception(
        "Risk column not found. Please send a screenshot of your CSV file."
    )

target_col = risk_columns[0]

X = df.drop(target_col, axis=1)
y = df[target_col]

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
# Prediction
# ==========================
y_pred = model.predict(X_test)

# ==========================
# Evaluation
# ==========================
print("\n===== MODEL PERFORMANCE =====\n")

print(f"Accuracy  : {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision : {precision_score(y_test, y_pred):.4f}")
print(f"Recall    : {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score  : {f1_score(y_test, y_pred):.4f}")

# ==========================
# Confusion Matrix
# ==========================
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ==========================
# Save Confusion Matrix
# ==========================
plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Credit Scoring Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()

plt.savefig("../screenshots/confusion_matrix.png")

print("\nConfusion Matrix saved successfully!")

# ==========================
# Save Model
# ==========================
joblib.dump(
    model,
    "../models/credit_model.pkl"
)

print("Model saved successfully!")

plt.show()