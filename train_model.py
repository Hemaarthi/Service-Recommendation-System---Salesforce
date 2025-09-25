# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# 1. Load data
data = pd.read_csv('dummy_leads.csv')

# 2. Clean data
for col in ['Industry', 'Location', 'Service']:
    data[col] = data[col].astype(str).str.strip().str.title()

# 3. Define features and target
X = data[['Industry', 'Location', 'NumberOfEmployees']]
y = data['Service']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Create preprocessing and model pipeline
categorical = ['Industry', 'Location']
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical)
], remainder='passthrough')  # NumberOfEmployees goes through as is

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=100, random_state=42))
])

# 6. Train
pipeline.fit(X_train, y_train)

# 7. Evaluate
y_pred = pipeline.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))

# 8. Save model
joblib.dump(pipeline, 'service_recommendation_model.joblib')
print("✅ Model saved as service_recommendation_model.joblib")
