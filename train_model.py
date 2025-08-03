import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load data
df = pd.read_csv("data/data.csv")

# 🔍 Print original columns
print("\n🔍 Original column names:")
print(list(df.columns))

# 🔧 Clean column names
df.columns = df.columns.str.strip()
df.columns = df.columns.str.lower()

print("\n✅ Cleaned column names:")
print(list(df.columns))

# 🔁 Check if 'churn' is present
if "churn" not in df.columns:
    raise KeyError("❌ Column 'Churn' not found even after cleaning!")

# Split features and labels
X = df.drop("churn", axis=1)
y = df["churn"]

# Encode categorical features
X = pd.get_dummies(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
with open("models/churn_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\n✅ Model trained and saved successfully!")