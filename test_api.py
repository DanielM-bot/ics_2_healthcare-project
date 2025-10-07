#!/usr/bin/env python3
"""
Test script for the healthcare API
"""

import requests
import json

def test_api():
    """Test the healthcare API with sample symptoms."""
    
    # Test data
    test_data = {
        "message": "headache fatigue cough runny nose",
        "patientInfo": {
            "language": "English",
            "age": 25,
            "gender": "male"
        }
    }
    
    try:
        # Make request to the API
        response = requests.post(
            'http://localhost:5000/api/chat',
            headers={'Content-Type': 'application/json'},
            json=test_data,
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ API Response:")
            print(json.dumps(result, indent=2))
        else:
            print(f"❌ API Error: {response.status_code}")
            print(response.text)
            
    except requests.exceptions.ConnectionError:
        print("❌ Connection Error: Flask app is not running")
        print("Please start the Flask app with: python app.py")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    test_api()
