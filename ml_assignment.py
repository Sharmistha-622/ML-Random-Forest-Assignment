"""
Machine Learning Assignment
Breast Cancer Prediction using Random Forest Classifier
Metrics: Accuracy and F1-Score

Run with:  python ml_assignment.py
Graphs open in separate windows; close each window to continue.
They are also saved in the "graphs" folder.
"""

# ============================================================
# Step 0: Student Details
# ============================================================
STUDENT_NAME = "Sharmistha Mazumdar"
print("Machine Learning Assignment")
print("Submitted by:", STUDENT_NAME)
print()

# ============================================================
# Step 1: Import the Libraries
# ============================================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

print("All libraries imported successfully")
os.makedirs("graphs", exist_ok=True)
print()

# ============================================================
# Step 2: Load the Dataset
# ============================================================
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)   # features (input)
y = pd.Series(data.target, name="target")                  # labels (output)

print("Shape of features X:", X.shape)
print("Shape of target y  :", y.shape)
print("Classes:", list(data.target_names))
print(X.head())
print()

# ============================================================
# Step 3: Explore the Data
# ============================================================
print("Missing values in the dataset:", X.isnull().sum().sum())
print()
print("Number of patients in each class:")
print(y.value_counts().rename({0: "malignant (0)", 1: "benign (1)"}))

plt.figure(figsize=(5, 4))
labels_named = y.map({0: "Malignant", 1: "Benign"})
sns.countplot(x=labels_named, hue=labels_named, palette={"Malignant": "#e74c3c", "Benign": "#2ecc71"}, legend=False)
plt.title("Number of Patients in Each Class")
plt.xlabel("Diagnosis"); plt.ylabel("Count")
plt.tight_layout(); plt.savefig("graphs/figure_1.png"); plt.show()
print()

# ============================================================
# Step 4: Split the Data into Training and Testing Sets
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Training set:", X_train.shape[0], "patients")
print("Testing set :", X_test.shape[0], "patients")
print()

# ============================================================
# Step 5: Create the Random Forest Model
# ============================================================
model = RandomForestClassifier(n_estimators=100, random_state=42)
print(model)
print()

# ============================================================
# Step 6: Train the Model
# ============================================================
model.fit(X_train, y_train)
print("Model training completed")
print()

# ============================================================
# Step 7: Make Predictions on the Test Data
# ============================================================
y_pred = model.predict(X_test)

comparison = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": y_pred[:10]})
print("First 10 predictions:")
print(comparison)
print()

# ============================================================
# Step 8: Evaluate with Two Metrics
# ============================================================
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("=" * 40)
print("       MODEL EVALUATION RESULTS")
print("=" * 40)
print(f"Metric 1 - Accuracy : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
print(f"Metric 2 - F1-Score : {f1:.4f}  ({f1 * 100:.2f}%)")
print("=" * 40)
print()

# ============================================================
# Step 9: Confusion Matrix
# ============================================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=data.target_names, yticklabels=data.target_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("graphs/figure_2.png"); plt.show()

print("Correct predictions:", cm[0, 0] + cm[1, 1], "out of", cm.sum())
print()

# ============================================================
# Step 10: Full Classification Report
# ============================================================
print(classification_report(y_test, y_pred, target_names=data.target_names))
print()

# ============================================================
# Step 11: Check for Overfitting with Stratified K-Fold Cross-Validation
# ============================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_acc = cross_val_score(model, X_train, y_train, cv=skf, scoring="accuracy")
cv_f1 = cross_val_score(model, X_train, y_train, cv=skf, scoring="f1")

print("Accuracy in each fold:", np.round(cv_acc, 4))
print("F1-Score in each fold:", np.round(cv_f1, 4))
print()
print(f"Mean CV Accuracy: {cv_acc.mean():.4f}  (+/- {cv_acc.std():.4f})")
print(f"Mean CV F1-Score: {cv_f1.mean():.4f}  (+/- {cv_f1.std():.4f})")
print()
train_acc = accuracy_score(y_train, model.predict(X_train))
print(f"Training accuracy: {train_acc:.4f}")
print(f"Testing accuracy : {accuracy:.4f}")
print()

# ============================================================
# Step 12: Visualise the Two Metrics
# ============================================================
labels = ["Accuracy", "F1-Score"]
cv_scores = [cv_acc.mean(), cv_f1.mean()]
test_scores = [accuracy, f1]

x = np.arange(len(labels))
plt.figure(figsize=(6, 4))
b1 = plt.bar(x - 0.2, cv_scores, 0.4, label="Cross-validation (mean)", color="#3498db")
b2 = plt.bar(x + 0.2, test_scores, 0.4, label="Test set", color="#f39c12")
plt.bar_label(b1, fmt="%.3f"); plt.bar_label(b2, fmt="%.3f")
plt.xticks(x, labels); plt.ylim(0.8, 1.02)
plt.ylabel("Score"); plt.title("Random Forest: Accuracy and F1-Score")
plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig("graphs/figure_3.png"); plt.show()
print()

# ============================================================
# Step 13: Feature Importance
# ============================================================
importance = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)[:10]

plt.figure(figsize=(7, 4))
importance.sort_values().plot(kind="barh", color="#16a085")
plt.title("Top 10 Most Important Features")
plt.xlabel("Importance")
plt.tight_layout(); plt.savefig("graphs/figure_4.png"); plt.show()
print()

# ============================================================
# Step 14: Conclusion
# ============================================================
print("=" * 50)
print("                 FINAL SUMMARY")
print("=" * 50)
print("Student   :", STUDENT_NAME)
print("Algorithm : Random Forest Classifier (100 trees)")
print("Dataset   : Breast Cancer Wisconsin (569 patients, 30 features)")
print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"F1-Score  : {f1 * 100:.2f}%")
print(f"5-Fold CV : {cv_acc.mean() * 100:.2f}% accuracy")
print("=" * 50)
print()
