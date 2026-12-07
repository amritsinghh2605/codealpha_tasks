import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.metrics import roc_auc_score
import joblib
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Load Credit Scoring Dataset
print("Loading dataset...")

data = fetch_openml(
    name="credit-g",
    version=1,
    as_frame=True
)

df = data.frame

# Display dataset information
print("\nDataset Loaded Successfully!")
print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

# Step 2: Data Preprocessing

print("\n--- DATA PREPROCESSING ---")

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Target column distribution
print("\nCredit Class Distribution:")
print(df["class"].value_counts())

print("\nData Preprocessing Check Completed!")


# Step 3: Model Training

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

print("\n--- MODEL TRAINING ---")

# Separate features and target
X = df.drop("class", axis=1)
y = df["class"]

# Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(exclude=["number"]).columns

# Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

# Train and evaluate models
best_score = 0
best_pipeline = None
best_model_name = ""

for name, model in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("\nModel:", name)
    print("Accuracy:", accuracy)
    print("ROC-AUC Score:", auc)
    print(classification_report(y_test, predictions))

    if auc > best_score:
        best_score = auc
        best_pipeline = pipeline
        best_model_name = name

joblib.dump(best_pipeline, "credit_model.pkl")

print("\nBest Model:", best_model_name)
print("Best ROC-AUC:", best_score)
print("Model Saved Successfully!")

# Step 5: Final Credit Prediction

print("\n--- FINAL CREDIT PREDICTION ---")

# Take one customer from test data
sample_customer = X_test.iloc[[0]]

# Predict credit status
prediction = best_pipeline.predict(sample_customer)

print("Customer Credit Status:", prediction[0])

print("\nPrediction Completed Successfully!")

# Step 6: Confusion Matrix

predictions = best_pipeline.predict(X_test)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=best_pipeline.classes_
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=best_pipeline.classes_
)

display.plot(cmap="Blues")
plt.title("Credit Scoring Model - Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

print("Confusion Matrix Saved Successfully!")