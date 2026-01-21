import pandas as pd
import joblib
import os
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1. Create directory structure
if not os.path.exists('model'):
    os.makedirs('model')

# 2. Load Dataset (Built-in Wisconsin Diagnostic)
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# Mapping sklearn names to your specific project requirements
name_map = {
    'mean radius': 'radius_mean',
    'mean texture': 'texture_mean',
    'mean perimeter': 'perimeter_mean',
    'mean area': 'area_mean',
    'mean smoothness': 'smoothness_mean'
}
df = df.rename(columns=name_map)
df['diagnosis'] = data.target # 0 = Malignant, 1 = Benign in this specific dataset

# 3. Preprocessing & Feature Selection (Exactly 5 features)
selected_features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
X = df[selected_features]
y = df['diagnosis']

# Handle missing values (The built-in dataset is clean, but required by prompt)
X = X.fillna(X.mean())

# Feature Scaling (Mandatory for Logistic Regression)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Implement Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Evaluation
y_pred = model.predict(X_test)
print("--- Model Evaluation ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1-score:  {f1_score(y_test, y_pred):.4f}")

# 7. Model Persistence (Using Joblib)
joblib.dump(model, 'model/breast_cancer_model.pkl')
joblib.dump(scaler, 'model/scaler.pkl')

print("\n✅ Part A Complete: Model and Scaler saved in /model/ folder.")