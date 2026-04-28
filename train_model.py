import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report, confusion_matrix
import joblib
import os

def train_models():
    # Load data
    data_path = '../data/resume_data.csv'
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Running generate_data.py...")
        from generate_data import generate_synthetic_data
        generate_synthetic_data()
        
    df = pd.DataFrame(pd.read_csv(data_path))
    
    # Features and Targets
    features = ['keyword_match_score', 'num_action_verbs', 'readability_score', 
                'has_education', 'has_skills', 'has_experience', 'resume_length']
    
    X = df[features]
    y_score = df['ats_score']
    y_class = df['classification']
    
    # Split for Regression (ATS Score)
    X_train, X_test, y_score_train, y_score_test, y_class_train, y_class_test = train_test_split(
        X, y_score, y_class, test_size=0.2, random_state=42
    )
    
    # Train Regression Model
    print("Training ATS Score Predictor...")
    regressor = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    regressor.fit(X_train, y_score_train)
    
    # Evaluate Regression Model
    score_preds = regressor.predict(X_test)
    mse = mean_squared_error(y_score_test, score_preds)
    print(f"Regression Mean Squared Error: {mse:.2f}")
    
    # Train Classification Model
    print("Training ATS Classification Model...")
    classifier = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
    classifier.fit(X_train, y_class_train)
    
    # Evaluate Classification Model
    class_preds = classifier.predict(X_test)
    acc = accuracy_score(y_class_test, class_preds)
    print(f"Classification Accuracy: {acc:.2f}")
    print("\nClassification Report:\n", classification_report(y_class_test, class_preds))
    
    # Save models
    os.makedirs('../models', exist_ok=True)
    joblib.dump(regressor, '../models/ats_scorer.pkl')
    joblib.dump(classifier, '../models/ats_classifier.pkl')
    joblib.dump(X_train.columns.tolist(), '../models/features.pkl')
    print("Models saved successfully in 'models/' directory.")

if __name__ == "__main__":
    train_models()
