import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load data
df = pd.read_csv("data/Student_performance_data_.csv")
print("✅ Data loaded:", df.shape)

# EXACT 13 features from your CSV (matches app.py form)
feature_cols = ['Age', 'Gender', 'Ethnicity', 'ParentalEducation', 'StudyTimeWeekly', 
                'Absences', 'Tutoring', 'ParentalSupport', 'Extracurricular', 
                'Sports', 'Music', 'Volunteering', 'GPA']

X = df[feature_cols]
y = df['GradeClass']

print("✅ Features ready:", X.shape)

# Numeric vs Categorical (EXACT match)
numeric_features = ['Age', 'StudyTimeWeekly', 'Absences', 'GPA']
categorical_features = ['Gender', 'Ethnicity', 'ParentalEducation', 'Tutoring', 
                       'ParentalSupport', 'Extracurricular', 'Sports', 'Music', 'Volunteering']

# Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
    ])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# Save artifacts
os.makedirs("artifacts", exist_ok=True)
joblib.dump(pipeline, "artifacts/final_pipeline.joblib")

with open("artifacts/feature_names.json", "w") as f:
    json.dump(feature_cols, f)

label_encoder = LabelEncoder()
label_encoder.fit(y)
with open("artifacts/label_classes.json", "w") as f:
    json.dump(label_encoder.classes_.tolist(), f)

print("🎉 RETRAINED WITH ALL 13 FEATURES!")
print("✅ Ready for app.py")
