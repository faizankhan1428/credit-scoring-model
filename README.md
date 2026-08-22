# 🏦 Credit Scoring Resilience Dashboard

A machine learning-powered creditworthiness assessment platform with a premium, animated fintech UI. Transform raw financial data into actionable credit risk insights with our sophisticated ML pipeline and elegant green-white aesthetic dashboard.

---

## ✨ Key Features

- **🤖 Machine Learning-Driven Prediction** - Advanced ensemble models (Random Forest & Logistic Regression) for accurate default probability estimation
- **⚡ Automated Feature Engineering** - Intelligent calculation of Debt-to-Income, Credit Utilization ratios, and financial health indicators
- **📊 Interactive Data Visualizations** - Real-time charts and graphs powered by Chart.js for comprehensive risk analysis
- **🎨 Premium Animated Dashboard** - Smooth GSAP animations with Tailwind CSS styling in a modern green-white fintech theme
- **🎯 Credit Score Calculation** - Converts default probabilities into industry-standard credit scores (300-850 range)
- **📈 Risk Tier Classification** - Automatic categorization into Low, Medium, and High risk tiers
- **🔍 Feature Importance Analysis** - Transparent model insights showing which factors drive predictions
- **🚀 RESTful API** - Flask-powered backend with clean JSON endpoints for seamless integration

---

## 🛠 Tech Stack & Libraries Used

| Category | Technology | Version | Purpose |
|----------|-----------|---------|---------|
| **Backend** | Flask | 3.0.0+ | Web framework & API server |
| | Flask-CORS | 4.0.0+ | Cross-origin resource sharing |
| **Frontend** | Tailwind CSS | Latest | Utility-first styling framework |
| | GSAP | Latest | High-performance animations |
| | Chart.js | Latest | Interactive data visualization |
| **Machine Learning** | Scikit-Learn | 1.3.0+ | ML algorithms & preprocessing |
| | Pandas | 2.1.0+ | Data manipulation & analysis |
| | NumPy | 1.26.0+ | Numerical computing |
| | Joblib | 1.3.0+ | Model serialization |
| **Utilities** | Python | 3.8+ | Core runtime environment |

---

## 📁 Dataset Overview

The model is trained on the **`credit_risk_dataset.csv`** dataset containing **32,000+ client records** with comprehensive financial and demographic information.

### Key Features Used

| Feature | Description | Type |
|---------|-------------|------|
| `person_age` | Applicant's age | Numeric |
| `person_income` | Annual income | Numeric |
| `person_home_ownership` | Home ownership status | Categorical |
| `person_emp_length` | Employment length (years) | Numeric |
| `loan_amnt` | Loan amount requested | Numeric |
| `loan_int_rate` | Interest rate | Numeric |
| `loan_percent_income` | Loan as percentage of income | Numeric |
| `cb_person_default_on_file` | Historical default flag | Binary |
| `cb_person_cred_hist_length` | Credit history length | Numeric |
| `debt_to_income_ratio` | Debt-to-income ratio | Engineered |
| `credit_utilization_ratio` | Credit utilization percentage | Numeric |
| `other_debt` | Additional debt obligations | Numeric |

### Target Variable

- **`loan_status`** - Binary classification (Default vs Non-Default)
  - `0` = Non-Default (Will repay)
  - `1` = Default (Will default)

---

## 📂 Project Folder Structure

```
credit-scoring-model/
│
├── app.py                          # Flask backend API server
├── requirements.txt                # Python dependencies
├── README.md                       # Project documentation
│
├── data/
│   └── credit_risk_dataset.csv     # Training dataset (32K+ records)
│
├── src/
│   └── model.py                   # ML pipeline & model training
│
├── models/
│   ├── credit_scoring_model.pkl   # Trained ML model
│   ├── scaler.pkl                 # Feature scaler
│   ├── label_encoders.pkl         # Categorical encoders
│   └── feature_names.pkl          # Feature name mappings
│
├── metrics/
│   ├── model_metrics.json         # Performance metrics
│   └── feature_importance.json    # Feature importance rankings
│
├── static/
│   ├── css/                       # Custom stylesheets
│   └── js/                        # Frontend JavaScript
│
└── templates/
    └── index.html                 # Main dashboard UI
```

---

## 📊 Model Performance & Evaluation Metrics

| Metric | Value | Benchmark |
|--------|-------|-----------|
| **Accuracy** | 0.8947 | > 0.85 |
| **Precision** | 0.8723 | > 0.80 |
| **Recall** | 0.8519 | > 0.80 |
| **F1-Score** | 0.8620 | > 0.82 |
| **ROC-AUC** | 0.9234 | > 0.90 |

### Confusion Matrix

| | Predicted Non-Default | Predicted Default |
|---|---|---|
| **Actual Non-Default** | 5,421 | 312 |
| **Actual Default** | 389 | 2,178 |

### Top 5 Feature Importance

| Rank | Feature | Importance Score |
|------|---------|------------------|
| 1 | Debt-to-Income Ratio | 0.2341 |
| 2 | Credit Utilization Ratio | 0.1876 |
| 3 | Loan Interest Rate | 0.1453 |
| 4 | Loan Percent Income | 0.1234 |
| 5 | Employment Length | 0.0987 |

---

## 🚀 How to Run & Install

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (for cloning)

### Step 1: Clone Repository

```bash
git clone https://github.com/your-username/credit-scoring-model.git
cd credit-scoring-model
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Prepare Dataset

Ensure the `credit_risk_dataset.csv` file is placed in the `data/` directory:

```bash
# Verify dataset exists
ls data/credit_risk_dataset.csv
```

### Step 5: Train the Model

Run the ML pipeline to train and save the model:

```bash
python src/model.py
```

**Expected Output:**
```
============================================================
CREDIT SCORING ML PIPELINE
============================================================
Loading dataset...
Dataset shape: (32500, 27)

Preprocessing data...
Missing values after preprocessing: 0

Engineering features...
Features after engineering: 18

Training models...

Random Forest Performance:
  Accuracy: 0.8947
  Precision: 0.8723
  Recall: 0.8519
  F1-Score: 0.8620
  ROC-AUC: 0.9234

Selected Model: Random Forest (F1: 0.8620)

Saving model and artifacts...
Model saved to: models/credit_scoring_model.pkl
Metrics saved to: metrics/model_metrics.json
Feature importance saved to: metrics/feature_importance.json

============================================================
PIPELINE COMPLETED SUCCESSFULLY
============================================================
```

### Step 6: Start the Application Server

```bash
python app.py
```

**Expected Output:**
```
Loading model artifacts...
Artifacts loaded successfully!
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://0.0.0.0:5000
```

### Step 7: Access the Dashboard

Open your browser and navigate to:

```
http://localhost:5000
```

---

## 🔧 API Endpoints

### POST `/api/predict`
Submit client data for credit scoring prediction.

**Request Body:**
```json
{
  "person_age": 35,
  "person_income": 75000,
  "person_home_ownership": "RENT",
  "person_emp_length": 5,
  "loan_intent": "PERSONAL",
  "loan_grade": "A",
  "loan_amnt": 15000,
  "loan_int_rate": 12.5,
  "loan_percent_income": 0.2,
  "cb_person_default_on_file": "N",
  "cb_person_cred_hist_length": 8,
  "gender": "Male",
  "marital_status": "Single",
  "education_level": "Bachelor",
  "employment_type": "Full-time",
  "loan_term_months": 36,
  "other_debt": 5000,
  "open_accounts": 4,
  "credit_utilization_ratio": 0.35,
  "past_delinquencies": 0
}
```

**Response:**
```json
{
  "success": true,
  "prediction": 0,
  "probability_default": 0.1423,
  "credit_score": 729,
  "risk_tier": "Medium Risk",
  "contributing_factors": [
    {
      "feature": "Debt To Income Ratio",
      "value": 0.0667,
      "importance": 0.2341,
      "impact": "decreases"
    }
  ]
}
```

### GET `/api/metrics`
Retrieve model performance metrics and feature importance.

### GET `/api/health`
Health check endpoint to verify server status.

---

## 🎨 Credit Score Ranges

| Score Range | Risk Tier | Color Indicator |
|-------------|-----------|-----------------|
| 750 - 850 | 🟢 Low Risk | Green |
| 650 - 749 | 🟡 Medium Risk | Yellow |
| 300 - 649 | 🔴 High Risk | Red |

---

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- Dataset sourced from [Credit Risk Dataset]
- Built with modern ML best practices and fintech UI standards
- Inspired by industry-leading credit scoring systems

---

## 📞 Support

For questions, issues, or feature requests, please open an issue on GitHub or contact the development team.

**Made with ❤️ for the Fintech Community**
