#!/usr/bin/env python3
"""
Test script for the AI disease prediction model
"""

import joblib
import sqlite3
import json

def test_ai_model():
    """Test the trained AI model with sample symptoms."""
    
    # Load the trained model
    try:
        model = joblib.load('models/symptom_classifier.joblib')
        symptom_binarizer = joblib.load('models/symptom_binarizer.joblib')
        class_mapping = joblib.load('models/class_mapping.joblib')
        print("✅ AI model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Test cases
    test_cases = [
        "fever, cough, sore throat, runny nose",
        "headache, nausea, sensitivity to light",
        "abdominal pain, diarrhea, vomiting",
        "chest pain, shortness of breath, fatigue",
        "joint pain, swelling, stiffness"
    ]
    
    print("\n🧪 Testing AI Model with sample symptoms:")
    print("=" * 50)
    
    for i, symptoms in enumerate(test_cases, 1):
        print(f"\nTest Case {i}: {symptoms}")
        
        try:
            # Preprocess symptoms
            symptoms_list = [s.strip().lower() for s in symptoms.split(',')]
            
            # Convert to binary features
            symptoms_binary = symptom_binarizer.transform([symptoms_list])
            
            # Get prediction probabilities
            probabilities = model.predict_proba(symptoms_binary)[0]
            
            # Get top 3 predictions
            top_indices = probabilities.argsort()[-3:][::-1]
            
            print("Top 3 Predictions:")
            for j, idx in enumerate(top_indices):
                disease = class_mapping[idx]
                confidence = probabilities[idx] * 100
                print(f"  {j+1}. {disease} ({confidence:.1f}%)")
                
        except Exception as e:
            print(f"  ❌ Error: {e}")
    
    # Test database connection
    print("\n🗄️ Testing Database Connection:")
    print("=" * 30)
    
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        
        # Check AI diseases table
        c.execute('SELECT COUNT(*) FROM ai_diseases')
        disease_count = c.fetchone()[0]
        print(f"✅ AI Diseases in database: {disease_count}")
        
        # Check questions table
        c.execute('SELECT COUNT(*) FROM ai_questions')
        question_count = c.fetchone()[0]
        print(f"✅ AI Questions in database: {question_count}")
        
        # Show sample diseases
        c.execute('SELECT disease_name, symptoms, medications FROM ai_diseases LIMIT 3')
        sample_diseases = c.fetchall()
        
        print("\nSample Diseases:")
        for disease in sample_diseases:
            print(f"  • {disease[0]}")
            print(f"    Symptoms: {disease[1][:50]}...")
            print(f"    Medications: {disease[2][:50]}...")
            print()
        
        conn.close()
        
    except Exception as e:
        print(f"❌ Database error: {e}")

if __name__ == "__main__":
    test_ai_model()
