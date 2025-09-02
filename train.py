# train.py
import argparse
import pandas as pd
import joblib, json
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os

# -----------------------------
# Parse args
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="Path to CSV dataset")
parser.add_argument("--target", required=True, help="Target column name")
args = parser.parse_args()

# -----------------------------
# Load dataset
# -----------------------------
df = pd.read_csv(args.data)
target = args.target

# Select top 3 important features
SELECTED_FEATURES = [
    "Vehicle Monthly Distance Km",
    "Frequency of Traveling by Air",
    "Vehicle Type"
]

X = df[SELECTED_FEATURES]
y = df[target]

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocess
categorical = X.select_dtypes(include=["object"]).columns.tolist()
numeric = X.select_dtypes(exclude=["object"]).columns.tolist()

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", StandardScaler(), numeric)
])

# Model
model = Pipeline([
    ("preprocess", preprocess),
    ("model", RandomForestRegressor(n_estimators=200, random_state=42))
])

model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
metrics = {
    "mse": mean_squared_error(y_test, y_pred),
    "r2": r2_score(y_test, y_pred)
}
print("✅ Evaluation:", metrics)

# Save
os.makedirs("artifacts", exist_ok=True)
joblib.dump(model, "artifacts/model.joblib")
with open("artifacts/model_meta.json", "w") as f:
    json.dump({
        "target": target,
        "features": SELECTED_FEATURES,
        "metrics": metrics
    }, f)

print("✅ Model + metadata saved!")
