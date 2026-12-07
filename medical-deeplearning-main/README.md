# HealthCare AI Assistant

An intelligent, full-stack, clinical decision-support web platform designed for disease prediction using Deep Neural Networks. This project is developed as a major academic project for the **Department of Artificial Intelligence and Data Science**, **Narayana Engineering College, Nellore**.

---

## Developer Profile
* **Developer Name:** V. Sai Yasaswi
* **Department:** Artificial Intelligence and Data Science
* **Institution:** Narayana Engineering College, Nellore
* **Project Role:** Full-Stack & Deep Learning Developer

---

## Technical Stack
* **Backend Framework:** Python Flask
* **Deep Learning Framework:** TensorFlow & Keras (Sequential API)
* **Scientific Computing & Preprocessing:** Pandas, NumPy, Scikit-Learn (`StandardScaler`), Joblib
* **Frontend UI Framework:** Bootstrap 5 (Glassmorphic Medical Dashboard)
* **Frontend Logic:** Vanilla JavaScript (Dynamic Form Generation & Live Prediction State Handling)
* **Styling & Theme:** Vanilla CSS3 (Custom CSS Properties, Light/Dark Mode Toggle, Micro-Animations)

---

## Core Machine Learning Architecture

The system contains two independent deep classification pipelines under a single unified hospital dashboard:

### 1. Hypertension Prediction
* **Feature Count:** 14 parameters
  * *Numerical (8):* Age, BMI, Cholesterol, Systolic BP, Diastolic BP, Sleep Duration, Heart Rate, Glucose
  * *Categorical (6):* Gender, Smoking Status, Physical Activity Level, Family History, Diabetes, Employment Status
* **Target Variable:** `Hypertension` (Mapped as `Low` = 0, `High` = 1)
* **Categorical Mapping Rules:**
  * `Smoking_Status`: `{"Never": 0, "Former": 1, "Current": 2}`
  * `Physical_Activity_Level`: `{"Low": 0, "Moderate": 1, "High": 2}`
  * `Family_History`: `{"No": 0, "Yes": 1}`
  * `Diabetes`: `{"No": 0, "Yes": 1}`
  * `Gender`: `{"Female": 0, "Male": 1}`
  * `Employment_Status`: `{"Unemployed": 0, "Employed": 1, "Retired": 2}`
* **Model Layer Topology:**
  * `Input(shape=(14,))`
  * `Dense(32, activation='relu')`
  * `Dense(16, activation='relu')`
  * `Dense(8, activation='relu')`
  * `Dense(1, activation='sigmoid')`
* **Compilation:** Adam Optimizer (learning_rate=0.001), Binary Crossentropy Loss, Accuracy tracking.
* **Epochs:** 5 epochs with a batch size of 256 and a 20% validation split.

### 2. Cancer Prediction
* **Feature Count:** 8 parameters
  * *Numerical (4):* Age, BMI, Physical Activity (hrs/wk), Alcohol Intake (times/wk)
  * *Categorical (4):* Gender, Smoking, Genetic Risk Level, Cancer History
* **Target Variable:** `Diagnosis` (0 = No Cancer / Low Risk, 1 = Cancer / High Risk)
* **Categorical Mapping Rules:**
  * `Gender`: `{"Male": 0, "Female": 1}`
  * `Smoking`: `{"No": 0, "Yes": 1}`
  * `GeneticRisk`: `{"Low": 0, "Medium": 1, "High": 2}`
  * `CancerHistory`: `{"No": 0, "Yes": 1}`
* **Model Layer Topology:**
  * `Input(shape=(8,))`
  * `Dense(2, activation='relu')`
  * `Dense(1, activation='sigmoid')`
* **Compilation:** Adam Optimizer, Binary Crossentropy Loss.
* **Epochs:** 200 epochs with a 20% validation split.

---

## Directory Structure
```
healthcare-ai-assistant/
│   app.py                      # Flask Application Entrypoint
│   requirements.txt            # Python Dependencies
│   README.md                   # Project Documentation
├───dataset/                    # Directory for CSV Datasets
│       cancer_dataset.csv      # (Placed automatically on copy or via Web UI)
│       hypertension_dataset.csv
├───models/                     # Trained Artifacts Cache
│       cancer_model.keras      # Saved Keras HDF5 models
│       hypertension_model.keras
│       cancer_scaler.pkl       # Saved Scikit-Learn scalers
│       hypertension_scaler.pkl
├───static/
│   ├───css/
│   │       style.css           # UI Styling (Variables + Glassmorphism)
│   ├───js/
│   │       script.js           # Frontend Forms Engine & Theme Toggle
│   └───images/                 # Generated Illustrations
│           hero_illustration.png
│           cancer_card.png
│           hypertension_card.png
└───templates/
        base.html               # Main Navigation & Footer Layout
        index.html              # Main Landing Page Dashboard
        cancer.html             # Cancer Prediction Form & Results
        hypertension.html       # Hypertension Prediction Form & Results
        about.html              # Explanatory Academic Articles
        contact.html            # Developer Inquiry Form
```

---

## Installation & Running

Follow these steps to deploy and run the project locally:

### 1. Prerequisite Installations
Ensure you have **Python 3.9 - 3.11** installed.

### 2. Set Up Virtual Environment
Navigate to the project root directory in PowerShell or Command Prompt:
```bash
# Create a virtual environment
python -m venv venv

# Activate on Windows (PowerShell)
.\venv\Scripts\Activate.ps1

# Activate on Windows (Command Prompt)
.\venv\Scripts\activate.bat
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Start the Application
Execute the Flask server:
```bash
python app.py
```
Open your web browser and navigate to: `http://localhost:5000`

---

## Dynamic Operations & UI Highlights

1. **Automatic Initialization**: On app start, the backend checks for `models/cancer_model.keras` and `models/hypertension_model.keras`. If missing but datasets exist, it trains them automatically in a separate background thread without locking server initialization.
2. **Missing Dataset Error Alerts**: If the CSV files are missing, the UI displays a red alert instructing the user where to place them and renders a drag-and-drop CSV uploader.
3. **Web-based Retraining**: Users can click the **Retrain Model** button in the dashboard, which triggers model recompilation and fits models on updated datasets instantly via polling API routes.
4. **Interactive Risk Gauges**: Outputs show a probability bar from 0% to 100%, an absolute confidence factor, a clinical recommendation alert box, and a details table containing the exact user parameters submitted.
5. **Persistent Theme Engine**: Seamlessly switch between Light and Dark mode using the toggle in the header. The preference is cached in the browser's `localStorage` and persists across reloads.
