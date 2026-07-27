import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# =====================================================================
# 1. INPUT PHASE: Load and Understand the Balanced Dataset
# =====================================================================
# Load the classic Iris Benchmark Dataset (150 balanced samples, 3 classes)
iris_data = load_iris()
X = iris_data.data  # Dimensions: Sepal/Petal Length & Width
y = iris_data.target  # Classes: Setosa, Versicolor, Virginica

print("=== INPUT STAGE: DATASET LOADED ===")
print(f"Total Balanced Samples: {X.shape[0]}")
print(f"Dimensions/Features: {iris_data.feature_names}")
print(f"Target Classes: {iris_data.target_names}\n")

# =====================================================================
# 2. PROCESS PHASE: Structural Integrity & Preprocessing
# =====================================================================
# Step A: Shuffle & Split the data (Strictly 80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, shuffle=True
)
print("=== PROCESS STAGE: DATA SPLIT & PREPROCESSING ===")
print(f"Training Set Size (80% for Pattern Recognition): {X_train.shape[0]}")
print(f"Testing Set Size (20% for Validation): {X_test.shape[0]}")

# Step B: Feature Scaling (The Gatekeeper Rule: Mean = 0, Variance = 1)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Feature scaling successfully applied to prevent range bias.\n")

# Step C: Model Workflow (Instantiate -> Fit -> Predict)
# Initializing with K=5 as highlighted in the manual blueprint example
k_initial = 5
knn_model = KNeighborsClassifier(n_neighbors=k_initial)

# FIT: Let the model analyze history and memorize the coordinate map
knn_model.fit(X_train_scaled, y_train)

# PREDICT: Pass testing features to let the algorithm apply its logic
y_predictions = knn_model.predict(X_test_scaled)

# =====================================================================
# 3. OUTPUT PHASE: Diagnostic Validation Tools
# =====================================================================
print("=== OUTPUT STAGE: VALIDATION PERFORMANCE ===")

# Diagnostic Tool A: The Confusion Matrix Grid (TP, FP, FN, TN Tracking)
conf_matrix = confusion_matrix(y_test, y_predictions)
print("\n--- Diagnostic Confusion Matrix Grid ---")
print(conf_matrix)
print("(Rows represent Actual Categories | Columns represent Predicted Categories)")

# Diagnostic Tool B: Strategic Trade-Offs (Precision, Recall, & F1-Score)
print("\n--- Detailed Classification Performance Metrics ---")
print(classification_report(y_test, y_predictions, target_names=iris_data.target_names))

# Diagnostic Tool C: Target F1-Score (The Harmonic Mean)
macro_f1 = f1_score(y_test, y_predictions, average='macro')
print(f"Final Model F1-Score (Macro Average): {macro_f1:.4f}\n")

# =====================================================================
# 4. TUNING THE ENGINE: Hyperparameter Optimization (Elbow Method)
# =====================================================================
print("=== TUNING STAGE: CALCULATING ERROR RATES FOR THE ELBOW GRAPH ===")
error_rates = []

# Loop through K values from 1 (Potential Overfitting) to 40
k_range = range(1, 41)
for k in k_range:
    knn_tuning = KNeighborsClassifier(n_neighbors=k)
    knn_tuning.fit(X_train_scaled, y_train)
    y_tuning_pred = knn_tuning.predict(X_test_scaled)
    
    # Calculate the mean error rate where prediction doesn't equal actual values
    error_rates.append(np.mean(y_tuning_pred != y_test))

print("Plotting the architectural 'Tuning the Engine' graph...")

# Generate the Error Rate vs K Value plot to visually catch "The Elbow"
plt.figure(figsize=(11, 5))
plt.plot(
    k_range, error_rates, 
    color='#1f77b4', linestyle='--', 
    marker='o', markerfacecolor='#ff7f0e', markersize=8
)
plt.title("Tuning the Engine: Error Rate vs. K Value (Locating the Elbow Point)")
plt.xlabel("Hyperparameter Value (K)")
plt.ylabel("Testing Error Rate")
plt.xticks(np.arange(1, 41, step=2))
plt.grid(True, linestyle=':', alpha=0.6)
plt.show()