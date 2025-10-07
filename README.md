# Healthcare Appointment System

A comprehensive healthcare management system with AI symptom checking and appointment booking capabilities.

## Features

### 🏥 Patient Features
- **AI Health Assistant**: Get personalized health advice based on symptoms, age, and gender
- **Symptom Checker**: Comprehensive symptom analysis with pain scale and duration tracking
- **Appointment Booking**: Easy appointment scheduling with multiple hospital branches
- **Real-time Feedback**: Immediate confirmation and appointment ID generation

### 👨‍⚕️ Doctor Features
- **Secure Login**: Doctor authentication system
- **Appointment Dashboard**: View all patient appointments in real-time
- **Patient Details**: Click on patient names to see full appointment information
- **Status Management**: Update appointment status (pending, confirmed, cancelled, completed)
- **Notes System**: Add medical notes and comments to appointments
- **Doctor Management**: Add new doctors to the system with usernames and passwords
- **Patient Conversations**: Real-time messaging system to communicate with patients
- **Tabbed Interface**: Easy navigation between appointments and conversations

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- pip package manager

### Installation

1. **Clone or download the project files**

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**
   ```bash
   python app.py
   ```

4. **Open your browser and navigate to**
   - Main page: `http://localhost:5000` (or open `index.html`)
   - Symptom checker: `symptoms.html`
   - Book appointments: `appointments.html`
   - Doctor portal: `doctor-login.html`
   - Patient chat: `patient-chat.html`

## 📋 System Architecture

### Database Schema
- **appointments**: Stores all patient appointment data
- **doctors**: Doctor authentication and profile information
- **diseases**: Medical condition database with age/gender specific treatments
- **symptoms**: Symptom-disease mapping for AI analysis

### API Endpoints
- `POST /api/book-appointment`: Book new appointments
- `POST /api/doctor-login`: Doctor authentication
- `GET /api/appointments`: Retrieve all appointments
- `GET /api/appointments/<id>`: Get specific appointment details
- `PUT /api/appointments/<id>/update-status`: Update appointment status
- `POST /api/chat`: AI health assistant endpoint
- `GET /api/doctors`: Retrieve all doctors
- `POST /api/doctors`: Add new doctor
- `GET /api/conversations`: Get all patient conversations
- `GET /api/conversations/<patient_name>`: Get specific patient conversation
- `POST /api/conversations`: Send message in conversation
 - `POST /api/train-model` (multipart/form-data): upload CSV and train model
 - `POST /api/predict-disease`: predict disease + medication from symptoms

Note: Booking an appointment will send email/SMS notifications if configured via environment variables.

## 🔐 Doctor Login Credentials

**Default Doctor Accounts:**
- Username: `doctor1`, Password: `password123` (Dr. John Smith)
- Username: `danielthuranira@strathmore.edu`, Password: `DANte@123` (Dr. Daniel Thuranira)

## 📱 How to Use

### For Patients

1. **Check Symptoms**
   - Go to `symptoms.html`
   - Fill out basic information (age, gender)
   - Select symptoms and pain level
   - Click "Done - Complete Information"
   - Provide your name and detailed description
   - Get AI-powered health advice

2. **Book Appointment**
   - Go to `appointments.html`
   - Fill out the form with your details
   - Select preferred branch and time
   - Submit to get appointment confirmation

### For Doctors

1. **Login**
   - Go to `doctor-login.html`
   - Use your credentials to access the dashboard

2. **View Appointments**
   - See all appointments in a table format
   - Click "View Details" to see patient information

3. **Manage Appointments**
   - Update appointment status
   - Add medical notes
   - Track patient progress

## 🧪 Testing

Run the database test script to verify everything is working:
```bash
python test_database.py
```

## 🔧 Configuration
### AI Model (Custom Training)
Dataset CSV must include columns:
- `symptoms_text`: free-text symptoms description
- `disease`: target disease label
- `medication`: recommended medication/treatment for that disease

Training:
- POST to `/api/train-model` with form field `dataset` as the CSV file
- Artifacts saved under `model_artifacts/`

Prediction:
- POST to `/api/predict-disease` with JSON `{ "symptoms_text": "...", "selected_symptoms": ["..."] }`

### Adding New Doctors
Insert into the `doctors` table:
```sql
INSERT INTO doctors (username, password, name, specialization) 
VALUES ('newdoctor', 'securepassword', 'Dr. Jane Doe', 'Cardiology');
```

### Customizing Hospital Branches
Edit the branch options in `appointments.html`:
```html
<option value="newbranch">New Medical Centre</option>
```

### Notifications (Email/SMS)
Create a `.env` file in project root with:
```
SMTP_HOST=smtp.yourmail.com
SMTP_PORT=587
SMTP_USER=you@example.com
SMTP_PASS=your-app-password
SMTP_FROM=Clinic <you@example.com>

ADMIN_EMAIL=admin@example.com

TWILIO_ACCOUNT_SID=ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_AUTH_TOKEN=xxxxxxxxxxxxxxxxxxxxxxxxxxxx
TWILIO_FROM_NUMBER=+1234567890

# optional testing phone to receive SMS confirmations
TEST_PATIENT_PHONE=+2547xxxxxxx
```
## 🚨 Troubleshooting

### Common Issues

1. **Port 5000 already in use**
   - Change the port in `app.py`: `app.run(debug=True, port=5001)`

2. **Database errors**
   - Delete `medical_data.db` and restart the application
   - Check if all required tables are created

3. **CORS issues**
   - Ensure `flask-cors` is installed
   - Check browser console for error messages

### Debug Mode
The application runs in debug mode by default. Check the console for detailed error messages and API requests.

## 📊 Database Backup

The system uses SQLite, so you can easily backup the database:
```bash
cp medical_data.db backup_$(date +%Y%m%d).db
```

## 🔒 Security Notes

- This is a development system with basic authentication
- Passwords are stored in plain text (not recommended for production)
- Consider implementing proper password hashing and JWT tokens for production use

## 🤝 Contributing

Feel free to enhance the system with:
- Additional medical conditions and symptoms
- More sophisticated AI algorithms
- Better UI/UX design
- Additional security features
- Mobile app integration

## 📄 License

This project is open source and available under the MIT License.

---

**Note**: This system is for educational and development purposes. For production healthcare applications, ensure compliance with relevant medical data protection regulations (HIPAA, GDPR, etc.).
