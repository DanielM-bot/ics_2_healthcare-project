# app.py (corrected)
import os
import re
import json
import time
import sqlite3
import joblib
import pickle
import requests
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS

# ----------------------------
# Configuration / Artifacts
# ----------------------------
# Unified artifacts directory
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# Candidate artifact filenames we support (training scripts may produce any of these)
VECTORIZER_PKL = os.path.join(MODELS_DIR, "vectorizer.pkl")
CLASSIFIER_PKL = os.path.join(MODELS_DIR, "classifier.pkl")
SYMPTOM_CLASSIFIER_JOBLIB = os.path.join(MODELS_DIR, "symptom_classifier.joblib")
SYMPTOM_BINARIZER_JOBLIB = os.path.join(MODELS_DIR, "symptom_binarizer.joblib")
CLASS_MAPPING_JOBLIB = os.path.join(MODELS_DIR, "class_mapping.joblib")

# Load optional environment variables
from dotenv import load_dotenv
load_dotenv()

# ----------------------------
# Flask App setup
# ----------------------------
app = Flask(__name__)
CORS(app, origins=[
    'http://127.0.0.1:5000', 'http://localhost:5000',
    'http://127.0.0.1:5500', 'http://localhost:5500',
    'http://127.0.0.1:5501', 'http://localhost:5501'
])

# ----------------------------
# Helpers to load model artifacts
# ----------------------------
def load_model_artifacts():
    """
    Try to load model artifacts in a few common formats:
      - TF-IDF vectorizer + classifier (pickle)
      - symptom_classifier.joblib + symptom_binarizer.joblib + class_mapping.joblib (joblib)
    Returns a dict with available artifacts.
    """
    artifacts = {
        'vectorizer': None,
        'classifier': None,
        'symptom_binarizer': None,
        'symptom_model': None,
        'class_mapping': None
    }

    # Try pickle TF-IDF + classifier
    try:
        if os.path.isfile(VECTORIZER_PKL):
            with open(VECTORIZER_PKL, 'rb') as f:
                artifacts['vectorizer'] = pickle.load(f)
        if os.path.isfile(CLASSIFIER_PKL):
            with open(CLASSIFIER_PKL, 'rb') as f:
                artifacts['classifier'] = pickle.load(f)
    except Exception as e:
        print("Warning loading pickled vectorizer/classifier:", e)

    # Try joblib multi-label / binarizer based model
    try:
        if os.path.isfile(SYMPTOM_CLASSIFIER_JOBLIB):
            artifacts['symptom_model'] = joblib.load(SYMPTOM_CLASSIFIER_JOBLIB)
        if os.path.isfile(SYMPTOM_BINARIZER_JOBLIB):
            artifacts['symptom_binarizer'] = joblib.load(SYMPTOM_BINARIZER_JOBLIB)
        if os.path.isfile(CLASS_MAPPING_JOBLIB):
            artifacts['class_mapping'] = joblib.load(CLASS_MAPPING_JOBLIB)
    except Exception as e:
        print("Warning loading joblib artifacts:", e)

    return artifacts

# Load artifacts at startup (they can be reloaded later)
ARTIFACTS = load_model_artifacts()

# ----------------------------
# Admin config
# ----------------------------
ADMIN_USERNAME = 'danielthuranira22@gmail.com'
ADMIN_PASSWORD = 'DANte@123'

# ----------------------------
# Notification helpers
# ----------------------------
def send_email_notification(to_email: str, subject: str, body: str) -> bool:
    try:
        import smtplib
        from email.mime.text import MIMEText
        smtp_host = os.getenv('SMTP_HOST')
        smtp_port = int(os.getenv('SMTP_PORT', '587'))
        smtp_user = os.getenv('SMTP_USER')
        smtp_pass = os.getenv('SMTP_PASS')
        smtp_from = os.getenv('SMTP_FROM', smtp_user)
        if not (smtp_host and smtp_user and smtp_pass and smtp_from and to_email):
            print('Email not sent: SMTP env vars missing or to_email empty')
            return False
        msg = MIMEText(body)
        msg['Subject'] = subject
        msg['From'] = smtp_from
        msg['To'] = to_email
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True
    except Exception as e:
        print("Email send failed:", e)
        return False

def send_sms_notification(to_number: str, message: str) -> None:
    try:
        from twilio.rest import Client
        tw_sid = os.getenv('TWILIO_ACCOUNT_SID')
        tw_token = os.getenv('TWILIO_AUTH_TOKEN')
        tw_from = os.getenv('TWILIO_FROM_NUMBER')
        if not (tw_sid and tw_token and tw_from and to_number):
            return
        client = Client(tw_sid, tw_token)
        client.messages.create(body=message, from_=tw_from, to=to_number)
    except Exception as e:
        print("SMS send failed:", e)
        return

# ----------------------------
# Database initialization
# ----------------------------
def init_db():
    conn = sqlite3.connect('medical_data.db')
    c = conn.cursor()

    # diseases table (sample metadata)
    c.execute('''
        CREATE TABLE IF NOT EXISTS diseases (
            id INTEGER PRIMARY KEY,
            name TEXT,
            description TEXT,
            requires_lab_test BOOLEAN,
            treatment TEXT,
            min_age INTEGER,
            max_age INTEGER,
            gender TEXT,
            severity TEXT
        )
    ''')

    # symptoms table (disease_id -> symptom)
    c.execute('''
        CREATE TABLE IF NOT EXISTS symptoms (
            id INTEGER PRIMARY KEY,
            disease_id INTEGER,
            symptom TEXT,
            FOREIGN KEY (disease_id) REFERENCES diseases (id)
        )
    ''')

    # appointments
    c.execute('''
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            patient_email TEXT NOT NULL,
            hospital_branch TEXT NOT NULL,
            appointment_date TEXT NOT NULL,
            appointment_time TEXT,
            status TEXT DEFAULT 'pending',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            notes TEXT
        )
    ''')

    # doctors
    c.execute('''
        CREATE TABLE IF NOT EXISTS doctors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            name TEXT NOT NULL,
            specialization TEXT
        )
    ''')

    # Add email column to doctors if not exists
    try:
        c.execute('ALTER TABLE doctors ADD COLUMN email TEXT')
    except Exception:
        pass

    # Add availability column to doctors if not exists
    try:
        c.execute('ALTER TABLE doctors ADD COLUMN available INTEGER DEFAULT 1')
    except Exception:
        pass

    # Add doctor_code to doctors if not exists (e.g., 001, 002)
    try:
        c.execute('ALTER TABLE doctors ADD COLUMN doctor_code TEXT')
    except Exception:
        pass

    # Backfill doctor_code sequentially if missing
    try:
        c.execute('SELECT id, doctor_code FROM doctors ORDER BY id')
        rows = c.fetchall()
        next_num = 1
        for did, code in rows:
            if not code:
                code_str = f"{next_num:03d}"
                c.execute('UPDATE doctors SET doctor_code = ? WHERE id = ?', (code_str, did))
            next_num += 1
    except Exception:
        pass

    # deleted_doctors archive table
    c.execute('''
        CREATE TABLE IF NOT EXISTS deleted_doctors (
            id INTEGER,
            username TEXT,
            password TEXT,
            name TEXT,
            specialization TEXT,
            email TEXT,
            available INTEGER,
            doctor_code TEXT,
            deleted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Purge all existing doctor credentials on startup (per request)
    c.execute('DELETE FROM doctors')

    # conversations (chat history)
    c.execute('''
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            doctor_id INTEGER,
            message TEXT NOT NULL,
            sender_type TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (doctor_id) REFERENCES doctors (id)
        )
    ''')

    # ai_diseases: used by AI lookup / doctor feedback
    c.execute('''
        CREATE TABLE IF NOT EXISTS ai_diseases (
            disease_name TEXT PRIMARY KEY,
            symptoms TEXT,
            medications TEXT,
            description TEXT,
            confidence_threshold REAL DEFAULT 0.5,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # doctor_feedback for corrections
    c.execute('''
        CREATE TABLE IF NOT EXISTS doctor_feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_name TEXT NOT NULL,
            symptoms TEXT NOT NULL,
            doctor_diagnosis TEXT NOT NULL,
            doctor_notes TEXT,
            medications TEXT,
            doctor_id INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # ai_questions: diagnostic questions database
    c.execute('''
        CREATE TABLE IF NOT EXISTS ai_questions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            disease_name TEXT,
            question_text TEXT NOT NULL,
            question_type TEXT,
            expected_answers TEXT
        )
    ''')

    # persistent conversation state
    c.execute('''
        CREATE TABLE IF NOT EXISTS conversation_states (
            id TEXT PRIMARY KEY,
            status TEXT DEFAULT 'collecting_symptoms',
            current_question INTEGER DEFAULT 0,
            answers TEXT DEFAULT '{}',
            diagnosis TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()

# Initialize DB at startup
init_db()

# ----------------------------
# Utility / NLP helpers
# ----------------------------
BASIC_STOPWORDS = {'the','a','an','and','or','but','in','on','at','to','for','of','with','by','is','are','was','were','be','been','have','has','had','do','does','did','will','would','could','should'}

def preprocess_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s,]', ' ', text)  # keep commas and alphanumerics
    tokens = [t for t in text.split() if t not in BASIC_STOPWORDS]
    return " ".join(tokens)

def extract_symptoms(text: str):
    """
    Basic symptom extraction by keyword matching.
    You can extend this with a more sophisticated NER or symptom lexicon.
    """
    if not text:
        return []
    symptom_keywords = [
        'headache', 'fever', 'cough', 'fatigue', 'nausea', 'dizziness',
        'pain', 'sore throat', 'runny nose', 'sneezing', 'body ache', 'chills',
        'sweating', 'vomiting', 'diarrhea', 'constipation', 'rash', 'itch',
        'swelling', 'shortness of breath', 'chest pain', 'abdominal pain',
        'joint pain', 'loss of smell', 'loss of taste'
    ]
    text_lower = text.lower()
    found = []
    for kw in symptom_keywords:
        if kw in text_lower:
            found.append(kw)
    # dedupe
    return list(dict.fromkeys(found))

# ----------------------------
# AI prediction helper functions
# ----------------------------
def search_disease_in_excel(symptoms_text: str):
    """
    If you have 'real_no_lab_100.xlsx' in project root with columns: disease, symptoms, medications, description
    this function performs fuzzy matching. If library fuzzywuzzy is not installed, it falls back to None.
    """
    try:
        import pandas as pd
        try:
            from fuzzywuzzy import fuzz
        except Exception:
            # fuzzywuzzy not installed
            return None

        # Ensure file exists
        excel_path = 'real_no_lab_100.xlsx'
        if not os.path.isfile(excel_path):
            return None

        df = pd.read_excel(excel_path)
        symptom_list = [s.strip().lower() for s in symptoms_text.split(',') if s.strip()]
        matches = []
        for _, row in df.iterrows():
            row_symptoms = str(row.get('symptoms', '')).lower().split(',')
            row_symptoms = [s.strip() for s in row_symptoms if s.strip()]
            match_score = 0
            for sym in symptom_list:
                for ds in row_symptoms:
                    if fuzz.ratio(sym, ds) > 70:
                        match_score += 1
                        break
            if match_score > 0:
                matches.append({
                    'disease_name': row.get('disease') or row.get('disease_name'),
                    'symptoms': row.get('symptoms'),
                    'medications': row.get('medications', 'Consult a doctor'),
                    'description': row.get('description', ''),
                    'confidence': min(0.9, match_score / max(1, len(symptom_list)))
                })
        if matches:
            # return best confidence match
            return max(matches, key=lambda x: x['confidence'])
        return None
    except Exception as e:
        print("Excel search error:", e)
        return None

def get_simple_disease_prediction(symptoms_text: str):
    """
    Very small fallback dictionary-based matcher.
    """
    symptoms_lower = symptoms_text.lower()
    disease_keywords = {
        'Common cold (viral URI)': ['headache', 'fatigue', 'cough', 'runny nose', 'sneezing', 'sore throat'],
        'Viral gastroenteritis': ['nausea', 'vomiting', 'diarrhea', 'abdominal pain', 'stomach'],
        'Tension-type headache': ['headache', 'head pain', 'pressure', 'tension'],
        'Migraine without aura': ['headache', 'migraine', 'throbbing', 'sensitivity to light'],
        'Acute low back strain': ['back pain', 'lower back', 'strain', 'muscle pain']
    }
    best_match = None
    best_score = 0
    for disease, keywords in disease_keywords.items():
        score = sum(1 for kw in keywords if kw in symptoms_lower)
        if score > best_score:
            best_score = score
            best_match = disease
    if best_match:
        # try get details from ai_diseases if present
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('SELECT disease_name, symptoms, medications, description FROM ai_diseases WHERE disease_name = ?', (best_match,))
        row = c.fetchone()
        conn.close()
        if row:
            return {
                'disease_name': row[0],
                'symptoms': row[1],
                'medications': row[2],
                'description': row[3],
                'confidence': min(0.8, best_score * 0.2)
            }
        else:
            return {
                'disease_name': best_match,
                'symptoms': ' ,'.join(keywords),
                'medications': 'Consult a doctor for medication',
                'description': '',
                'confidence': min(0.8, best_score * 0.2)
            }
    return None

def get_ai_disease_prediction(symptoms_text: str, patient_info: dict):
    """
    High-level function that attempts:
      1) Excel lookup (if present)
      2) Trained model (vectorizer+classifier OR symptom_model + symptom_binarizer)
      3) Simple keyword matching fallback
    Returns a dict with keys: disease_name, symptoms, medications, description, confidence, source
    """
    # 1) Excel lookup
    excel_match = search_disease_in_excel(symptoms_text)
    if excel_match and excel_match.get('confidence', 0) > 0.5:
        excel_match['source'] = 'excel'
        return excel_match

    # 2) Model-based prediction
    artifacts = ARTIFACTS  # uses preloaded artifacts
    # If TFIDF vectorizer + classifier are present
    try:
        if artifacts.get('vectorizer') is not None and artifacts.get('classifier') is not None:
            vec = artifacts['vectorizer']
            clf = artifacts['classifier']
            X = vec.transform([symptoms_text])
            pred = clf.predict(X)[0]
            # If classifier has predict_proba
            prob = 0.0
            if hasattr(clf, 'predict_proba'):
                prob = float(clf.predict_proba(X)[0].max())
            # fetch ai_diseases details if present
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            c.execute('SELECT disease_name, symptoms, medications, description FROM ai_diseases WHERE disease_name = ?', (pred,))
            row = c.fetchone()
            conn.close()
            if row:
                return {
                    'disease_name': row[0],
                    'symptoms': row[1],
                    'medications': row[2],
                    'description': row[3],
                    'confidence': prob,
                    'source': 'model'
                }
            else:
                return {
                    'disease_name': pred,
                    'symptoms': '',
                    'medications': 'Consult a doctor',
                    'description': '',
                    'confidence': prob,
                    'source': 'model'
                }
        # If symptom model + binarizer exist (joblib RandomForest + MultiLabelBinarizer)
        if artifacts.get('symptom_model') is not None and artifacts.get('symptom_binarizer') is not None and artifacts.get('class_mapping') is not None:
            # Convert symptoms text to list of symptom tokens
            tokens = [s.strip().lower() for s in re.split(r'[,\n]', symptoms_text) if s.strip()]
            binarizer = artifacts['symptom_binarizer']
            X_bin = binarizer.transform([tokens])  # expects list of lists
            model = artifacts['symptom_model']
            probs = None
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(X_bin)[0]
                top_idx = int(probs.argmax())
                confidence = float(probs[top_idx])
            else:
                # fallback to predict
                pred = model.predict(X_bin)[0]
                confidence = 1.0
                # attempt to map pred to class via class_mapping if available
                # class_mapping could be a dict idx->label or label list
                top_idx = None
                pred = pred
            class_map = artifacts['class_mapping']
            if isinstance(class_map, dict):
                disease_name = class_map.get(top_idx, pred if top_idx is None else class_map.get(top_idx))
            elif isinstance(class_map, (list, tuple)):
                disease_name = class_map[top_idx] if top_idx is not None and top_idx < len(class_map) else pred
            else:
                disease_name = pred
            # fetch ai_diseases details
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            c.execute('SELECT disease_name, symptoms, medications, description FROM ai_diseases WHERE disease_name = ?', (disease_name,))
            row = c.fetchone()
            conn.close()
            return {
                'disease_name': row[0] if row else disease_name,
                'symptoms': row[1] if row else ','.join(tokens),
                'medications': row[2] if row else 'Consult a doctor',
                'description': row[3] if row else '',
                'confidence': confidence,
                'source': 'symptom_model'
            }
    except Exception as e:
        print("Model prediction error:", e)

    # 3) Simple matching fallback
    simple = get_simple_disease_prediction(symptoms_text)
    if simple:
        simple['source'] = 'simple_matching'
        return simple

    # If nothing found
    return None

# ----------------------------
# Conversation state persistence
# ----------------------------
def get_conversation_state(conversation_id: str):
    conn = sqlite3.connect('medical_data.db')
    c = conn.cursor()
    c.execute('SELECT status, current_question, answers, diagnosis FROM conversation_states WHERE id = ?', (conversation_id,))
    res = c.fetchone()
    conn.close()
    if res:
        status, current_question, answers_json, diagnosis_json = res
        try:
            answers = json.loads(answers_json) if answers_json else {}
        except Exception:
            answers = {}
        try:
            diagnosis = json.loads(diagnosis_json) if diagnosis_json else None
        except Exception:
            diagnosis = None
        state = {
            'status': status or 'collecting_symptoms',
            'current_question': current_question or 0,
            'answers': answers,
            'diagnosis': diagnosis
        }
    else:
        state = {
            'status': 'collecting_symptoms',
            'current_question': 0,
            'answers': {},
            'diagnosis': None
        }
    # runtime convenience fields
    state.setdefault('symptoms', state['answers'].get('symptoms', []))
    state.setdefault('questions_asked', state['answers'].get('questions_asked', []))
    state.setdefault('diagnosis_attempts', state['answers'].get('diagnosis_attempts', 0))
    state.setdefault('max_attempts', state['answers'].get('max_attempts', 5))
    state.setdefault('requires_doctor_review', state['answers'].get('requires_doctor_review', False))
    return state

def save_conversation_state(conversation_id: str, state: dict):
    conn = sqlite3.connect('medical_data.db')
    c = conn.cursor()
    answers_to_save = dict(state.get('answers') or {})
    answers_to_save['symptoms'] = state.get('symptoms', [])
    answers_to_save['questions_asked'] = state.get('questions_asked', [])
    answers_to_save['diagnosis_attempts'] = state.get('diagnosis_attempts', 0)
    answers_to_save['max_attempts'] = state.get('max_attempts', 5)
    answers_to_save['requires_doctor_review'] = state.get('requires_doctor_review', False)
    # Upsert
    c.execute('''
        INSERT OR REPLACE INTO conversation_states (id, status, current_question, answers, diagnosis, updated_at)
        VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    ''', (conversation_id, state.get('status'), state.get('current_question'), json.dumps(answers_to_save), json.dumps(state.get('diagnosis'))))
    conn.commit()
    conn.close()

# ----------------------------
# Question selection logic
# ----------------------------
def get_next_question(conversation_state: dict, patient_info: dict):
    symptoms = conversation_state.get('symptoms', [])
    asked_questions = conversation_state.get('questions_asked', [])

    # question banks for common symptoms
    symptom_questions = {
        'headache': [
            "How would you rate your headache pain on a scale of 1-10?",
            "Is the headache constant or does it come and go?",
            "Where is the headache located? (e.g., forehead, back of head, one side)"
        ],
        'fever': [
            "What is your current temperature (°C) if you've measured it?",
            "How long have you had the fever?",
            "Is the fever constant or does it come and go?"
        ],
        'cough': [
            "Is your cough dry or productive (with phlegm)?",
            "How long have you been coughing?",
            "Have you noticed blood when you cough?"
        ],
        'pain': [
            "Where is the pain located?",
            "How would you rate the pain on a scale of 1-10?",
            "Is the pain sharp, dull, throbbing, or burning?"
        ]
    }

    # Ask symptom-specific questions first
    for s in symptoms:
        for key, qlist in symptom_questions.items():
            if key in s.lower():
                for q in qlist:
                    if q not in asked_questions:
                        return q

    # fallback: general questions from ai_questions table
    conn = sqlite3.connect('medical_data.db')
    c = conn.cursor()
    c.execute('SELECT question_text FROM ai_questions ORDER BY id LIMIT 20')
    rows = c.fetchall()
    conn.close()
    for (q,) in rows:
        if q not in asked_questions:
            return q

    # no more questions
    return None

# ----------------------------
# Diagnosis attempt flow
# ----------------------------
def make_diagnosis_attempt(conversation_state, conversation_id, patient_info):
    conversation_state['diagnosis_attempts'] = conversation_state.get('diagnosis_attempts', 0) + 1

    if conversation_state.get('symptoms'):
        symptoms_text = ', '.join(conversation_state['symptoms'])
        result = get_ai_disease_prediction(symptoms_text, patient_info)
        if result and result.get('confidence', 0) >= 0.7:
            # finalize
            conversation_state['status'] = 'completed'
            conversation_state['diagnosis'] = {
                'disease_name': result.get('disease_name'),
                'confidence': result.get('confidence'),
                'symptoms': result.get('symptoms'),
                'medications': result.get('medications'),
                'source': result.get('source')
            }
            save_conversation_state(conversation_id, conversation_state)
            response_text = format_disease_response(conversation_state['diagnosis'], patient_info)
            return jsonify({'response': response_text, 'conversation_id': conversation_id, 'status': 'completed', 'diagnosis': conversation_state['diagnosis']})

        # If we've tried many times, escalate to doctor review fallback
        if conversation_state.get('diagnosis_attempts', 0) >= conversation_state.get('max_attempts', 5):
            return use_chatgpt_fallback(conversation_state, conversation_id, patient_info)

    # If not confident, ask next question
    next_q = get_next_question(conversation_state, patient_info)
    if next_q:
        conversation_state['status'] = 'asking_questions'
        conversation_state.setdefault('questions_asked', []).append(next_q)
        save_conversation_state(conversation_id, conversation_state)
        return jsonify({'response': next_q, 'conversation_id': conversation_id, 'status': 'asking_questions'})

    # If no questions left, fallback
    return use_chatgpt_fallback(conversation_state, conversation_id, patient_info)

# ----------------------------
# ChatGPT fallback (mock or real if API key present)
# ----------------------------
def use_chatgpt_fallback(conversation_state, conversation_id, patient_info):
    # If OPENAI_API_KEY is present, try to call OpenAI; otherwise use canned fallback
    openai_key = os.getenv('OPENAI_API_KEY')
    if openai_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            system_prompt = "You are a clinical triage assistant. Ask clarifying questions and provide a short triage suggestion. Use user's language preference."
            user_prompt = f"Symptoms: {', '.join(conversation_state.get('symptoms', []))}. Patient info: {patient_info}."
            chat = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],
                temperature=0.2
            )
            ai_text = chat.choices[0].message.content
            conversation_state['status'] = 'requires_doctor_review'
            conversation_state['diagnosis'] = {'disease': 'Needs professional review', 'confidence': 0.0, 'source': 'chatgpt'}
            save_conversation_state(conversation_id, conversation_state)
            return jsonify({'response': ai_text, 'conversation_id': conversation_id, 'status': 'requires_doctor_review', 'doctor_review_required': True})
        except Exception as e:
            print("OpenAI call failed:", e)
    # canned fallback
    language = patient_info.get('language', 'English').lower()
    if language.startswith('kiswahili'):
        response = ("Kulingana na dalili zako, napendekeza uwasiliane na daktari. "
                   "Kesi yako imepewa kipaumbele kwa ukaguzi wa kitaaluma. Daktari atakujibu hivi karibuni.\n\n"
                   "Wakati huo:\n- Pumzika vya kutosha\n- Kunywa maji mengi\n- Fuatilia dalili zako\n- Tafuta huduma ya matibabu ya haraka ikiwa dalili zinaendelea kuwa mbaya")
    else:
        response = ("Based on your symptoms, I recommend consulting with a doctor. "
                   "Your case has been flagged for professional review. A doctor will get back to you shortly.\n\n"
                   "In the meantime:\n- Get plenty of rest\n- Stay hydrated\n- Monitor your symptoms\n- Seek immediate medical attention if symptoms worsen")
    
    conversation_state['status'] = 'requires_doctor_review'
    conversation_state['diagnosis'] = {'disease': 'Needs professional review', 'confidence': 0.0, 'source': 'fallback'}
    save_conversation_state(conversation_id, conversation_state)
    return jsonify({'response': response, 'conversation_id': conversation_id, 'status': 'requires_doctor_review', 'doctor_review_required': True})

# ----------------------------
# Format disease response for display
# ----------------------------
def format_disease_response(diagnosis: dict, patient_info: dict):
    language = (patient_info.get('language') or 'English').lower()
    name = diagnosis.get('disease_name') or diagnosis.get('disease') or 'a medical condition'
    confidence = diagnosis.get('confidence', 0) * 100
    meds = diagnosis.get('medications') or 'Consult a doctor for specific medication'
    symptoms = diagnosis.get('symptoms') or ''

    if language.startswith('kiswahili'):
        resp = f"🏥 **UCHUNGUZI WA AI**\n\n**Ugonjwa:** {name}\n**Kiwango cha Uaminifu:** {confidence:.1f}%\n\n**Dalili:**\n{symptoms}\n\n**Dawa/Matibabu:**\n{meds}\n\n⚠️ **Kumbuka:** Hii si badala ya ushauri wa matibabu wa kitaaluma. Tafadhali wasiliana na mtaalamu."
    else:
        resp = f"🏥 **AI DIAGNOSIS**\n\n**Disease:** {name}\n**Confidence Level:** {confidence:.1f}%\n\n**Symptoms:**\n{symptoms}\n\n**Medications/Treatment:**\n{meds}\n\n⚠️ **Disclaimer:** This is not a substitute for professional medical advice. Please consult a healthcare provider."
    return resp

def get_language_specific_response(message_type: str, language: str = 'English', **kwargs):
    """Get language-specific responses for common messages"""
    language = language.lower()
    
    responses = {
        'welcome': {
            'english': 'Hello! I\'m your AI health assistant. Please describe your symptoms in detail.',
            'kiswahili': 'Habari! Mimi ni msaidizi wako wa afya wa AI. Tafadhali eleza dalili zako kwa undani.'
        },
        'ask_symptoms': {
            'english': 'Please describe the symptoms you\'re experiencing in detail.',
            'kiswahili': 'Tafadhali eleza dalili unazohisi kwa undani.'
        },
        'error_generic': {
            'english': 'Sorry, I encountered an error. Please try again.',
            'kiswahili': 'Samahani, kumetokea hitilafu. Tafadhali jaribu tena.'
        },
        'doctor_review': {
            'english': 'Your symptoms require professional evaluation. I\'ve forwarded your case to a doctor.',
            'kiswahili': 'Dalili zako zinahitaji tathmini ya kitaaluma. Nimewasilisha kesi yako kwa daktari.'
        }
    }
    
    if language.startswith('kiswahili'):
        return responses.get(message_type, {}).get('kiswahili', responses.get(message_type, {}).get('english', ''))
    else:
        return responses.get(message_type, {}).get('english', '')

# ----------------------------
# API Endpoints
# ----------------------------

@app.route('/api/train-model', methods=['POST'])
def train_model_endpoint():
    """
    Accepts a multipart/form-data with file field 'dataset' (CSV or XLSX)
    Expected columns: 'symptoms_text', 'disease', 'medication' OR training script 'train_ai_model.py' can be used offline.
    This endpoint trains a TF-IDF + LogisticRegression model and saves vectorizer/classifier in models/.
    """
    try:
        if 'dataset' not in request.files:
            return jsonify({'error': 'Upload a CSV/XLSX file as form field "dataset"'}), 400
        file = request.files['dataset']
        import pandas as pd
        df = pd.read_csv(file) if file.filename.lower().endswith('.csv') else pd.read_excel(file)
        # check required columns
        if 'symptoms_text' not in df.columns or 'disease' not in df.columns:
            return jsonify({'error': 'Dataset must contain columns "symptoms_text" and "disease"'}), 400
        texts = df['symptoms_text'].fillna('').astype(str).tolist()
        labels = df['disease'].fillna('').astype(str).tolist()

        # train TF-IDF + LogisticRegression
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        vec = TfidfVectorizer(stop_words='english', ngram_range=(1,2), min_df=1)
        X = vec.fit_transform(texts)
        clf = LogisticRegression(max_iter=2000)
        clf.fit(X, labels)

        # Save artifacts
        with open(VECTORIZER_PKL, 'wb') as f:
            pickle.dump(vec, f)
        with open(CLASSIFIER_PKL, 'wb') as f:
            pickle.dump(clf, f)

        # refresh in-memory ARTIFACTS
        global ARTIFACTS
        ARTIFACTS = load_model_artifacts()

        return jsonify({'success': True, 'message': 'Model trained and saved', 'num_samples': len(texts), 'num_classes': len(set(labels))})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-disease', methods=['POST'])
def predict_disease():
    try:
        payload = request.json or {}
        symptoms_text = payload.get('symptoms_text', '') or ''
        selected_symptoms = payload.get('selected_symptoms', []) or []
        combined = (symptoms_text or '') + ' ' + ' '.join(selected_symptoms or [])
        patient_info = payload.get('patientInfo', {})

        result = get_ai_disease_prediction(combined, patient_info)
        if result:
            return jsonify({'success': True, 'disease': result})
        else:
            return jsonify({'success': False, 'message': 'No diagnosis found. Please consult a doctor or use chat for further evaluation.'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/chat', methods=['POST'])
def chat_endpoint():
    """
    Conversational endpoint: accepts JSON:
      {
         "message": "I have fever and cough",
         "patientInfo": { "age": 20, "gender": "male", "language": "English", "selectedSymptoms": [...], "painLevel": 5, ... },
         "conversation_id": "conv_..."
      }
    Returns a JSON with either a follow-up question, diagnosis, or doctor-review flag.
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        user_message = (data.get('message') or '').strip()
        patient_info = data.get('patientInfo', {}) or {}
        conversation_id = data.get('conversation_id') or f"conv_{int(time.time())}_{os.urandom(4).hex()}"

        # Retrieve or create conversation state
        state = get_conversation_state(conversation_id)

        # If this is a new conversation and there's a message, try to extract symptoms
        if state.get('status') in [None, 'collecting_symptoms'] and user_message:
            # Extract from message and also include any selectedSymptoms passed in patientInfo
            extracted = extract_symptoms(user_message)
            selected = patient_info.get('selectedSymptoms') or patient_info.get('selected_symptoms') or []
            # normalize selected list
            selected_clean = [s.strip().lower() for s in selected if s]
            state.setdefault('symptoms', [])
            state['symptoms'].extend(extracted + selected_clean)
            # dedupe
            state['symptoms'] = list(dict.fromkeys([s for s in state['symptoms'] if s]))

            # try a diagnosis attempt
            save_conversation_state(conversation_id, state)
            return make_diagnosis_attempt(state, conversation_id, patient_info)

        # If status is asking_questions and user replied, store the answer
        if state.get('status') == 'asking_questions' and user_message:
            last_q = None
            if state.get('questions_asked'):
                last_q = state['questions_asked'][-1]
            if last_q:
                state.setdefault('answers', {})[last_q] = user_message
                # Optionally extract symptoms from answer
                extra = extract_symptoms(user_message)
                for e in extra:
                    if e not in state['symptoms']:
                        state['symptoms'].append(e)
                save_conversation_state(conversation_id, state)
                return make_diagnosis_attempt(state, conversation_id, patient_info)

        # If conversation already completed
        if state.get('status') == 'completed':
            return jsonify({'response': 'Diagnosis already complete. Type "restart" to start again.', 'conversation_id': conversation_id, 'status': 'completed', 'diagnosis': state.get('diagnosis')})

        # No actionable input: ask user to describe symptoms
        save_conversation_state(conversation_id, state)
        welcome_msg = get_language_specific_response('welcome', patient_info.get('language', 'English'))
        return jsonify({'response': welcome_msg, 'conversation_id': conversation_id, 'status': state.get('status')})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': 'Server error', 'details': str(e)}), 500

# ----------------------------
# Doctor feedback, appointments, doctor management, conversations endpoints
# (kept close to your original code but simplified for clarity)
# ----------------------------

@app.route('/api/doctor-feedback', methods=['POST'])
def doctor_feedback():
    try:
        data = request.json or {}
        patient_name = data.get('patient_name')
        symptoms = data.get('symptoms')
        doctor_diagnosis = data.get('doctor_diagnosis')
        doctor_notes = data.get('doctor_notes', '')
        medications = data.get('medications', '')
        doctor_id = data.get('doctor_id')
        if not all([patient_name, symptoms, doctor_diagnosis]):
            return jsonify({'error': 'Missing required fields'}), 400
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO doctor_feedback (patient_name, symptoms, doctor_diagnosis, doctor_notes, medications, doctor_id)
            VALUES (?, ?, ?, ?, ?, ?)
        ''', (patient_name, symptoms, doctor_diagnosis, doctor_notes, medications, doctor_id))
        # Upsert into ai_diseases to improve knowledge
        c.execute('''
            INSERT OR REPLACE INTO ai_diseases (disease_name, symptoms, medications, description, confidence_threshold, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        ''', (doctor_diagnosis, symptoms, medications, f"Doctor-confirmed: {doctor_diagnosis}", 0.9))
        conn.commit()
        conn.close()
        return jsonify({'success': True, 'message': 'Doctor feedback stored and AI DB updated'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/retrain-model', methods=['POST'])
def retrain_model():
    # placeholder: real retraining should be triggered as a background job or a dedicated script
    return jsonify({'success': True, 'message': 'Retraining scheduled (placeholder)'}), 200

@app.route('/api/book-appointment', methods=['POST'])
def book_appointment():
    try:
        data = request.json or {}
        patient_name = data.get('patient_name')
        patient_email = data.get('patient_email')
        hospital_branch = data.get('hospital_branch')
        appointment_date = data.get('appointment_date')
        appointment_time = data.get('appointment_time', '09:00')
        if not all([patient_name, patient_email, hospital_branch, appointment_date]):
            return jsonify({'error': 'Missing required fields'}), 400
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('''
            INSERT INTO appointments (patient_name, patient_email, hospital_branch, appointment_date, appointment_time)
            VALUES (?, ?, ?, ?, ?)
        ''', (patient_name, patient_email, hospital_branch, appointment_date, appointment_time))
        appointment_id = c.lastrowid
        conn.commit()
        conn.close()
        # notifications (best-effort)
        try:
            send_email_notification(patient_email, 'Appointment Confirmation', f'Thank you {patient_name}. Appointment ID: {appointment_id}.')
        except Exception:
            pass
        return jsonify({'success': True, 'appointment_id': appointment_id})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/doctor-login', methods=['POST'])
def doctor_login():
    try:
        data = request.json or {}
        username = (data.get('username') or '').strip()
        password = (data.get('password') or '').strip()
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        # Admin login shortcut
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            return jsonify({'success': True, 'role': 'admin', 'doctor_id': None, 'doctor_name': 'Administrator', 'specialization': 'Admin'}), 200
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        # allow login by username or email
        c.execute('SELECT id, username, name, specialization FROM doctors WHERE (username = ? OR email = ?) AND password = ?', (username, username, password))
        row = c.fetchone()
        conn.close()
        if row:
            return jsonify({'success': True, 'role': 'doctor', 'doctor_id': row[0], 'doctor_name': row[2], 'specialization': row[3]})
        return jsonify({'error': 'Invalid credentials'}), 401
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/admin-login', methods=['POST'])
def admin_login():
    try:
        data = request.json or {}
        username = (data.get('username') or '').strip()
        password = (data.get('password') or '').strip()
        if not username or not password:
            return jsonify({'error': 'Username and password required'}), 400
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            return jsonify({'success': True, 'role': 'admin'}), 200
        # send alert email on invalid attempt
        try:
            send_email_notification(
                to_email=ADMIN_USERNAME,
                subject='Admin Login Alert',
                body=f'Failed admin login attempt with username: {username} at {datetime.now().isoformat()}'
            )
        except Exception:
            pass
        return jsonify({'error': 'Invalid admin credentials'}), 401
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/appointments', methods=['GET'])
def get_appointments():
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('SELECT id, patient_name, patient_email, hospital_branch, appointment_date, appointment_time, status, created_at, notes FROM appointments ORDER BY appointment_date, appointment_time')
        rows = c.fetchall()
        conn.close()
        appts = []
        for r in rows:
            appts.append({
                'id': r[0], 'patient_name': r[1], 'patient_email': r[2], 'hospital_branch': r[3],
                'appointment_date': r[4], 'appointment_time': r[5], 'status': r[6], 'created_at': r[7], 'notes': r[8]
            })
        return jsonify(appts)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/appointments/<int:appointment_id>/update-status', methods=['PUT'])
def update_appointment_status(appointment_id):
    try:
        data = request.json or {}
        status = data.get('status')
        notes = data.get('notes', '')
        if not status:
            return jsonify({'error': 'Status is required'}), 400
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('SELECT patient_name, patient_email, hospital_branch, appointment_date, appointment_time FROM appointments WHERE id = ?', (appointment_id,))
        appt = c.fetchone()
        if not appt:
            conn.close()
            return jsonify({'error': 'Appointment not found'}), 404
        c.execute('UPDATE appointments SET status = ?, notes = ? WHERE id = ?', (status, notes, appointment_id))
        conn.commit()
        conn.close()
        # notify patient
        try:
            if appt[1]:
                send_email_notification(appt[1], 'Appointment Update', f"Your appointment status is now: {status}. Notes: {notes}")
        except Exception:
            pass
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/doctors', methods=['GET', 'POST'])
def doctors():
    try:
        if request.method == 'GET':
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            c.execute('SELECT id, username, name, specialization, email, COALESCE(available,1), doctor_code FROM doctors')
            rows = c.fetchall()
            conn.close()
            return jsonify([{'id': r[0], 'username': r[1], 'name': r[2], 'specialization': r[3], 'email': r[4], 'available': bool(r[5]), 'doctor_code': r[6]} for r in rows])
        else:
            data = request.json or {}
            username = data.get('username') or data.get('email')
            email = data.get('email') or username
            password = data.get('password')
            name = data.get('name')
            specialization = data.get('specialization','General Medicine')
            if not all([username, password, name, email]):
                return jsonify({'error': 'Username/email, password, and name required'}), 400
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            # Compute next doctor_code based on next id
            c.execute('SELECT COALESCE(MAX(id),0) FROM doctors')
            max_id = c.fetchone()[0] or 0
            next_code = f"{(max_id + 1):03d}"
            c.execute('INSERT INTO doctors (username, password, name, specialization, email, available, doctor_code) VALUES (?, ?, ?, ?, ?, 1, ?)', (username, password, name, specialization, email, next_code))
            did = c.lastrowid
            conn.commit(); conn.close()
            # Notify doctor via email (best-effort)
            sent = False
            try:
                sent = send_email_notification(email, 'DanteMedicare Doctor Account Created', f'Hello {name},\n\nYou have been added as a doctor on DanteMedicare.\nUsername: {email}\nTemporary password: {password}\nPlease log in and change your password.\n\nThank you.')
            except Exception as e:
                print('Email send attempt error:', e)
            return jsonify({'success': True, 'doctor_id': did, 'email_sent': bool(sent)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/doctors/<int:doctor_id>', methods=['DELETE'])
def delete_doctor(doctor_id: int):
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        # Archive doctor before deletion
        c.execute('SELECT id, username, password, name, specialization, email, available, doctor_code FROM doctors WHERE id = ?', (doctor_id,))
        row = c.fetchone()
        if not row:
            conn.close()
            return jsonify({'error': 'Doctor not found'}), 404
        c.execute('INSERT INTO deleted_doctors (id, username, password, name, specialization, email, available, doctor_code) VALUES (?, ?, ?, ?, ?, ?, ?, ?)', row)
        # Delete after archiving
        c.execute('DELETE FROM doctors WHERE id = ?', (doctor_id,))
        changes = conn.total_changes
        conn.commit(); conn.close()
        if changes == 0:
            return jsonify({'error': 'Doctor not found'}), 404
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/doctors/<int:doctor_id>/availability', methods=['PUT'])
def update_doctor_availability(doctor_id: int):
    try:
        data = request.json or {}
        available = data.get('available')
        if available is None:
            return jsonify({'error': 'available boolean required'}), 400
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('UPDATE doctors SET available = ? WHERE id = ?', (1 if available else 0, doctor_id))
        if c.rowcount == 0:
            conn.close();
            return jsonify({'error': 'Doctor not found'}), 404
        conn.commit(); conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/admin/prescriptions', methods=['GET'])
def admin_prescriptions():
    """Return list of doctor feedback (diagnoses) as prescription history."""
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('''
            SELECT id, patient_name, symptoms, doctor_diagnosis, medications, doctor_id, created_at
            FROM doctor_feedback ORDER BY created_at DESC
        ''')
        rows = c.fetchall(); conn.close()
        results = []
        for r in rows:
            results.append({
                'id': r[0],
                'patient_name': r[1],
                'symptoms': r[2],
                'diagnosis': r[3],
                'medications': r[4],
                'doctor_id': r[5],
                'created_at': r[6]
            })
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/conversations', methods=['GET', 'POST'])
def conversations_list_or_send():
    try:
        if request.method == 'GET':
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            c.execute('SELECT DISTINCT patient_name, doctor_id, MAX(timestamp) as last_message_time FROM conversations GROUP BY patient_name, doctor_id ORDER BY last_message_time DESC')
            rows = c.fetchall()
            conn.close()
            return jsonify([{'patient_name': r[0], 'doctor_id': r[1], 'last_message_time': r[2]} for r in rows])
        else:
            data = request.json or {}
            patient_name = data.get('patient_name'); doctor_id = data.get('doctor_id'); message = data.get('message'); sender_type = data.get('sender_type')
            if not all([patient_name, message, sender_type]):
                return jsonify({'error': 'patient_name, message, sender_type required'}), 400
            conn = sqlite3.connect('medical_data.db')
            c = conn.cursor()
            c.execute('INSERT INTO conversations (patient_name, doctor_id, message, sender_type) VALUES (?, ?, ?, ?)', (patient_name, doctor_id, message, sender_type))
            mid = c.lastrowid
            conn.commit(); conn.close()
            return jsonify({'success': True, 'message_id': mid})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/conversations/<patient_name>', methods=['GET'])
def get_patient_conversation(patient_name):
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('SELECT id, patient_name, doctor_id, message, sender_type, timestamp FROM conversations WHERE patient_name = ? ORDER BY timestamp ASC', (patient_name,))
        rows = c.fetchall()
        conn.close()
        return jsonify([{'id': r[0], 'patient_name': r[1], 'doctor_id': r[2], 'message': r[3], 'sender_type': r[4], 'timestamp': r[5]} for r in rows])
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/conversations/<int:message_id>', methods=['PUT'])
def edit_conversation_message(message_id: int):
    try:
        data = request.json or {}
        new_message = data.get('message')
        if not new_message:
            return jsonify({'error': 'New message content is required'}), 400
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('UPDATE conversations SET message = ? WHERE id = ?', (new_message, message_id))
        if c.rowcount == 0:
            conn.close()
            return jsonify({'error': 'Message not found'}), 404
        conn.commit(); conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/doctor-activity', methods=['GET'])
def doctor_activity_summary():
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        # messages per doctor
        c.execute('''
            SELECT d.id, d.name, d.username, COUNT(c.id) as messages_sent
            FROM doctors d
            LEFT JOIN conversations c ON c.doctor_id = d.id AND c.sender_type = 'doctor'
            GROUP BY d.id, d.name, d.username
            ORDER BY messages_sent DESC
        ''')
        rows = c.fetchall()
        summary = [{'doctor_id': r[0], 'doctor_name': r[1], 'username': r[2], 'messages_sent': r[3]} for r in rows]
        conn.close()
        return jsonify(summary)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/deleted-doctors', methods=['GET'])
def list_deleted_doctors():
    try:
        conn = sqlite3.connect('medical_data.db')
        c = conn.cursor()
        c.execute('SELECT id, username, name, specialization, email, available, doctor_code, deleted_at FROM deleted_doctors ORDER BY deleted_at DESC')
        rows = c.fetchall(); conn.close()
        return jsonify([
            {
                'id': r[0], 'username': r[1], 'name': r[2], 'specialization': r[3],
                'email': r[4], 'available': bool(r[5]) if r[5] is not None else None,
                'doctor_code': r[6], 'deleted_at': r[7]
            } for r in rows
        ])
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ----------------------------
# Run server
# ----------------------------
if __name__ == '__main__':
    # reload artifacts in case training happened between restarts
    ARTIFACTS = load_model_artifacts()
    init_db()
    app.run(debug=True, host='0.0.0.0', port=5000)
