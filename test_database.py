#!/usr/bin/env python3
"""
Test script to verify the database setup and appointment functionality
"""

import sqlite3
import json
from datetime import datetime, timedelta

def test_database():
    """Test the database connection and tables"""
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        
        print("✅ Database connection successful")
        
        # Check if tables exist
        c.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = c.fetchall()
        print(f"✅ Tables found: {[table[0] for table in tables]}")
        
        # Check appointments table structure
        c.execute("PRAGMA table_info(appointments)")
        columns = c.fetchall()
        print(f"✅ Appointments table columns: {[col[1] for col in columns]}")
        
        # Check doctors table structure
        c.execute("PRAGMA table_info(doctors)")
        columns = c.fetchall()
        print(f"✅ Doctors table columns: {[col[1] for col in columns]}")
        
        # Check conversations table structure
        c.execute("PRAGMA table_info(conversations)")
        columns = c.fetchall()
        print(f"✅ Conversations table columns: {[col[1] for col in columns]}")
        
        # Check sample data
        c.execute("SELECT COUNT(*) FROM doctors")
        doctor_count = c.fetchone()[0]
        print(f"✅ Sample doctors in database: {doctor_count}")
        
        c.execute("SELECT COUNT(*) FROM appointments")
        appointment_count = c.fetchone()[0]
        print(f"✅ Appointments in database: {appointment_count}")
        
        c.execute("SELECT COUNT(*) FROM conversations")
        conversation_count = c.fetchone()[0]
        print(f"✅ Conversations in database: {conversation_count}")
        
        # Test inserting a sample appointment
        tomorrow = (datetime.now() + timedelta(days=1)).strftime('%Y-%m-%d')
        c.execute('''
            INSERT INTO appointments (patient_name, patient_email, hospital_branch, appointment_date, appointment_time)
            VALUES (?, ?, ?, ?, ?)
        ''', ('Test Patient', 'test@example.com', 'main', tomorrow, '10:00'))
        
        appointment_id = c.lastrowid
        print(f"✅ Test appointment created with ID: {appointment_id}")
        
        # Test inserting a sample conversation
        c.execute('''
            INSERT INTO conversations (patient_name, doctor_id, message, sender_type)
            VALUES (?, ?, ?, ?)
        ''', ('Test Patient', 1, 'Hello doctor, I have a question', 'patient'))
        
        conversation_id = c.lastrowid
        print(f"✅ Test conversation created with ID: {conversation_id}")
        
        # Clean up test data
        c.execute('DELETE FROM appointments WHERE patient_email = ?', ('test@example.com',))
        c.execute('DELETE FROM conversations WHERE patient_name = ?', ('Test Patient',))
        conn.commit()
        print("✅ Test data cleaned up")
        
        conn.close()
        print("\n🎉 Database test completed successfully!")
        
    except Exception as e:
        print(f"❌ Database test failed: {e}")

if __name__ == "__main__":
    test_database()
