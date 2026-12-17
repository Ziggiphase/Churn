# Telco Customer Churn Predictor

A full-stack machine learning web application that predicts whether a telecom customer is likely to churn. Built with a **Scikit-Learn** Logistic Regression model, a **Flask** REST API backend, and a responsive **Tailwind CSS** frontend, ready for deployment on **Render**.

---

## Features

* **Real-Time Predictions:** Enter customer demographics, billing details, and subscribed services to get an instant churn prediction and probability score.
* **Consistent Preprocessing Pipeline:** Automatically applies the exact `OneHotEncoder`, `StandardScaler`, and `LabelEncoder` used during model training.
* **Modern UI:** Clean, responsive single-page interface built with Tailwind CSS.
* **Deployment Ready:** Configured with `gunicorn` and dynamic port binding for seamless deployment on Render.

---

## Tech Stack

* **Machine Learning:** Scikit-Learn, Pandas, NumPy, Joblib
* **Backend:** Flask, Gunicorn
* **Frontend:** HTML5, JavaScript (Fetch API), Tailwind CSS
* **Hosting:** Render

---

## Project Structure

```text
churn-app/
├── app.py                  # Flask backend and prediction API
├── requirements.txt        # Python dependencies
├── model.pkl               # Trained Logistic Regression model
├── ohe.pkl                 # Fitted OneHotEncoder
├── scaler.pkl              # Fitted StandardScaler
├── le.pkl                  # Fitted LabelEncoder for target variable
├── README.md               # Project documentation
└── templates/
    └── index.html          # Frontend web interface
```

---

## Local Setup & Installation

1. **Clone the repository:**

   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Create a virtual environment (optional but recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Ensure artifacts are present:** Make sure `model.pkl`, `ohe.pkl`, `scaler.pkl`, and `le.pkl` are in the root directory alongside `app.py`.

5. **Run the application:**

   ```bash
   python app.py
   ```

   Open your browser and go to `http://127.0.0.1:5000`.

---

## API Usage

You can also send requests directly to the `/predict` endpoint.

**Endpoint:** `POST /predict`\
**Content-Type:** `application/json`

**Example Request Body:**

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 12,
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 70.35,
  "TotalCharges": 844.20
}
```

**Example Response:**

```json
{
  "prediction": "Yes",
  "churn_probability": 74.12
}
```

---

## Deploying to Render

1. Push your project files (including the `.pkl` files) to a GitHub repository.
2. Log in to [Render](https://render.com/) and click **New +** > **Web Service**.
3. Connect your GitHub repository.
4. Configure the service settings:
   * **Runtime:** `Python 3`
   * **Build Command:** `pip install -r requirements.txt`
   * **Start Command:** `gunicorn app:app`
5. Click **Create Web Service**.

---

## Model Overview

* **Algorithm:** Logistic Regression (`sklearn.linear_model.LogisticRegression`)
* **Dataset:** Telco Customer Churn dataset (7,043 rows, 19 input features)
* **Preprocessing:**
  * Categorical features encoded using `OneHotEncoder(sparse_output=False)`
  * Numerical features (`SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`) scaled using `StandardScaler`
  * Target variable (`Churn`) encoded using `LabelEncoder`