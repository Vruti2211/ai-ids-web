# AI-Powered Network Threat Detection System

This project is a full-stack AI-based Intrusion Detection System (IDS) that detects network threats using Machine Learning models (XGBoost and LSTM).

---

## 🚀 Features

- Detects network threats using **XGBoost** and **LSTM**
- REST API built with **FastAPI**
- Frontend built using **React + Vite**
- Supports real-time prediction
- Model comparison (XGBoost vs LSTM)
- Clean and user-friendly UI

---

## 🏗️ Project Structure

ai-ids-web/
│
├── backend/ # FastAPI backend
│ ├── main.py
│ ├── models/
│ │ ├── xgb_model.pkl
│ │ ├── lstm_model.h5
│ │ └── lstm_scaler.pkl
│ └── requirements.txt
│
├── frontend/ # React frontend (Vite)
│ └── ids-ui/
│
├── data/ # Dataset files
│
└── README.md

yaml
Copy code

---

## ⚙️ Backend Setup (FastAPI)

### 1️⃣ Open Command Prompt in backend folder
cd backend

shell
Copy code

### 2️⃣ Create virtual environment
python -m venv venv

graphql
Copy code

### 3️⃣ Activate virtual environment (Windows)
venv\Scripts\activate

shell
Copy code

### 4️⃣ Install dependencies
pip install -r requirements.txt

shell
Copy code

### 5️⃣ Start backend server
uvicorn main:app --reload --port 8000

arduino
Copy code

Backend will run at:
http://127.0.0.1:8000

yaml
Copy code

Swagger API docs:
http://127.0.0.1:8000/docs

yaml
Copy code

---

## 🎨 Frontend Setup (React + Vite)

### 1️⃣ Open new Command Prompt
cd frontend\ids-ui

shell
Copy code

### 2️⃣ Install dependencies
npm install

shell
Copy code

### 3️⃣ Start frontend
npm run dev

arduino
Copy code

Frontend will run at:
http://localhost:5173

yaml
Copy code

---

## 🔍 How to Use

1. Paste **36 feature values** (comma or space separated)
2. Click:
   - **Predict with XGBoost**
   - **Predict with LSTM**
   - **Compare Both Models**
3. View results in the **Result Output** section

---

## 📊 Prediction Output

- **0 → Normal / Safe**
- **1 → Threat Detected**
- LSTM also shows **confidence score**

---

## 🧠 Models Used

- **XGBoost Classifier**
- **LSTM Neural Network (TensorFlow/Keras)**

---

## 🛡️ Technologies

- Python
- FastAPI
- React
- Vite
- TensorFlow
- XGBoost
- NumPy
- Pandas

---

## 👨‍💻 Author

**Vruti**

---

## 📌 Note

This project is for **educational and research purposes**.