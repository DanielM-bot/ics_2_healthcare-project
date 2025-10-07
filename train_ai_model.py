import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

def load_and_preprocess_data(filepath):
    """Load and preprocess the symptoms dataset."""
    # Load the dataset
    df = pd.read_excel(filepath)
    
    # Display basic info about the dataset
    print("Dataset Info:")
    print(df.info())
    print("\nFirst few rows:")
    print(df.head())
    
    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())
    
    # The dataset has 'disease_name' and 'typical_symptoms' columns
    X = df['typical_symptoms']  # Features (symptoms)
    y = df['disease_name']      # Target (disease)
    
    # Convert symptoms to binary features
    mlb = MultiLabelBinarizer()
    # Split symptoms by comma and strip whitespace
    X = X.apply(lambda x: [s.strip() for s in x.split(',')])
    X_binary = mlb.fit_transform(X)
    
    # Save the binarizer for later use
    os.makedirs('models', exist_ok=True)
    joblib.dump(mlb, 'models/symptom_binarizer.joblib')
    
    return X_binary, y, mlb.classes_

def train_model(X, y):
    """Train a RandomForest classifier on the symptoms data."""
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Train the model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate the model
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"\nModel Training Complete!")
    print(f"Training Accuracy: {train_score:.2f}")
    print(f"Test Accuracy: {test_score:.2f}")
    
    # Save the model
    joblib.dump(model, 'models/symptom_classifier.joblib')
    print("Model saved to 'models/symptom_classifier.joblib'")
    
    return model

def create_disease_database():
    """Create a comprehensive disease database with symptoms and medications."""
    import sqlite3
    
    # Load the original dataset to extract disease information
    df = pd.read_excel("real_no_lab_100.xlsx")
    
    # Connect to the medical database
    conn = sqlite3.connect('medical_data.db')
    c = conn.cursor()
    
    # Create a new table for AI-learned diseases
    c.execute('''
        CREATE TABLE IF NOT EXISTS ai_diseases (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT UNIQUE NOT NULL,
            symptoms TEXT NOT NULL,
            medications TEXT,
            description TEXT,
            confidence_threshold REAL DEFAULT 0.7,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create a table for doctor feedback
    c.execute('''
        CREATE TABLE IF NOT EXISTS doctor_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            symptoms TEXT NOT NULL,
            doctor_diagnosis TEXT NOT NULL,
            doctor_notes TEXT,
            medications TEXT,
            doctor_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (doctor_id) REFERENCES doctors (id)
        )
    ''')
    
    # Create a table for AI learning questions
    c.execute('''
        CREATE TABLE IF NOT EXISTS ai_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT NOT NULL,
            question_text TEXT NOT NULL,
            question_type TEXT NOT NULL,
            expected_answers TEXT,
            language TEXT DEFAULT 'English',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Drop and recreate the table to ensure schema is correct
    c.execute('DROP TABLE IF EXISTS ai_questions')
    c.execute('''
        CREATE TABLE ai_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT NOT NULL,
            question_text TEXT NOT NULL,
            question_type TEXT NOT NULL,
            expected_answers TEXT,
            language TEXT DEFAULT 'English',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Process each disease from the dataset
    for idx, row in df.iterrows():
        disease_name = row['disease_name']
        symptoms = row['typical_symptoms']
        medications = row['common_medicines']
        
        # Use medications from dataset, fallback to basic suggestions
        if not medications or medications.strip() == '':
            medications = get_basic_medications(disease_name)
        
        # Insert or update disease information
        c.execute('''
            INSERT OR REPLACE INTO ai_diseases 
            (disease_name, symptoms, medications, description, confidence_threshold)
            VALUES (?, ?, ?, ?, ?)
        ''', (disease_name, symptoms, medications, f"AI-learned disease: {disease_name}", 0.7))
        
        # Add some basic questions for each disease
        add_disease_questions(c, disease_name, symptoms)
    
    conn.commit()
    conn.close()
    print("Disease database created successfully!")

def get_basic_medications(disease_name):
    """Get basic medication suggestions for common diseases."""
    medication_map = {
        'Common Cold': 'Rest, Fluids, Acetaminophen, Decongestants',
        'Flu': 'Rest, Fluids, Oseltamivir (if early), Pain relievers',
        'Headache': 'Ibuprofen, Acetaminophen, Rest, Hydration',
        'Fever': 'Acetaminophen, Ibuprofen, Rest, Fluids',
        'Cough': 'Honey, Cough suppressants, Steam inhalation',
        'Sore Throat': 'Warm salt water gargle, Throat lozenges, Rest',
        'Nausea': 'Ginger, Small frequent meals, Anti-nausea medication',
        'Diarrhea': 'Oral rehydration solution, BRAT diet, Rest',
        'Constipation': 'Fiber, Water, Stool softeners, Exercise',
        'Insomnia': 'Sleep hygiene, Melatonin, Relaxation techniques'
    }
    
    # Try to find a match (case-insensitive)
    for key, meds in medication_map.items():
        if key.lower() in disease_name.lower() or disease_name.lower() in key.lower():
            return meds
    
    return 'Consult a doctor for specific medication recommendations'

def add_disease_questions(c, disease_name, symptoms):
    """Add interactive questions for disease diagnosis."""
    questions = [
        {
            'question': f"Have you experienced {symptoms.split(',')[0].strip()}?",
            'type': 'symptom_confirmation',
            'expected_answers': 'Yes,No,Not sure'
        },
        {
            'question': "How long have you been experiencing these symptoms?",
            'type': 'duration',
            'expected_answers': 'Less than 24 hours,Few days,About a week,Several weeks,More than a month'
        },
        {
            'question': "On a scale of 1-10, how severe are your symptoms?",
            'type': 'severity',
            'expected_answers': '1-3 (Mild),4-6 (Moderate),7-10 (Severe)'
        },
        {
            'question': "Have you taken any medication for these symptoms?",
            'type': 'medication_history',
            'expected_answers': 'Yes,No,Not sure'
        }
    ]
    
    for q in questions:
        c.execute('''
            INSERT INTO ai_questions 
            (disease_name, question_text, question_type, expected_answers)
            VALUES (?, ?, ?, ?)
        ''', (disease_name, q['question'], q['type'], q['expected_answers']))

if __name__ == "__main__":
    # Update this path to your dataset
    dataset_path = "real_no_lab_100.xlsx"
    
    print("Loading and preprocessing data...")
    X, y, classes = load_and_preprocess_data(dataset_path)
    
    print("\nTraining model...")
    model = train_model(X, y)
    
    # Save the class names for reference
    class_mapping = {i: cls for i, cls in enumerate(classes)}
    joblib.dump(class_mapping, 'models/class_mapping.joblib')
    print(f"\nClass mapping saved. Total classes: {len(classes)}")
    
    # Create a comprehensive disease database with symptoms and medications
    create_disease_database()
