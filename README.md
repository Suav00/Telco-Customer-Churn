# Telco-Customer-Churn-Prediction
Predicting telecom customer churn using machine learning, imbalance handling, threshold optimization, and explainable AI to identify high-risk customers and improve retention strategies.

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--Learn-ML-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-DeepLearning-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

# 📊 TL;DR — Headline Results

| Model | Accuracy | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | Competitive baseline | Moderate | Moderate | ~0.80 |
| Random Forest + Feature Selection | 77.68% | 71.9% | 0.631 | 🏆 0.834 |
| Artificial Neural Network (ANN) | 79.18% | Strong | Strong | 0.830 |
| Boosting Models (XGBoost/AdaBoost/GBM) | Competitive | High recall | Balanced | ~0.81–0.83 |

### Key Achievement
Built an end-to-end churn prediction pipeline that achieved strong ROC-AUC performance (~0.83) while prioritizing recall and interpretability for real-world customer retention use cases.

---

# 🎯 Project Goals

Predict telecom customer churn using machine learning and deep learning models while analyzing the business drivers behind customer retention and cancellation behavior.

This project demonstrates:

- Real-world classification workflows
- Class imbalance handling using SMOTETomek
- Feature engineering and feature selection
- Threshold optimization for business tradeoffs
- Ensemble learning and ANN comparison
- Explainable AI and feature importance analysis
- Business-oriented evaluation beyond simple accuracy

---

# 📁 Dataset

Dataset: IBM Telco Customer Churn Dataset

The dataset contains customer-level telecom information including:
- Demographics
- Account information
- Subscription services
- Billing details
- Contract types
- Internet services
- Payment methods

### Target Variable
`Churn`
- Yes = Customer left the company
- No = Customer stayed

### Why This Dataset?
Customer churn prediction is one of the most important business problems in subscription-based industries because retaining existing customers is significantly cheaper than acquiring new ones.

The dataset is especially useful because it combines:
- Numerical and categorical features
- Real business behavior patterns
- Imbalanced classification challenges
- Strong interpretability opportunities

---

# 🔬 Methodology — Step by Step

## 1. Exploratory Data Analysis (EDA)

Started with exploratory analysis to understand customer behavior patterns and churn distribution.

### Findings:
- Month-to-month contracts had significantly higher churn rates
- Customers with higher monthly charges churned more frequently
- Long-term contracts strongly reduced churn probability
- Short tenure customers were much more likely to leave
- Fiber optic internet customers showed elevated churn behavior

These observations directly influenced the feature engineering and modeling strategy.

---

## 2. Data Cleaning & Preprocessing

Performed full preprocessing pipeline including:

- Missing value handling
- Categorical encoding
- Numerical scaling
- Data type corrections
- Duplicate checks
- Train-test splitting

### Encoding Strategy
Used categorical encoding techniques to convert service and contract variables into model-ready numerical representations.

---

## 3. Handling Class Imbalance

Customer churn datasets are naturally imbalanced because most customers do not leave.

To address this:
- Applied **SMOTETomek**
- Combined oversampling and undersampling techniques
- Improved minority class prediction performance

### Why This Matters
In churn prediction, predicting “no churn” for everyone can still produce deceptively high accuracy. Recall and class balance matter more than raw accuracy alone.

---

## 4. Feature Engineering & Selection

Built and refined features to improve predictive performance and interpretability.

### Key Feature Categories

| Category | Examples | Purpose |
|---|---|---|
| Customer tenure | tenure | Customer loyalty duration |
| Financial features | MonthlyCharges, TotalCharges | Spending behavior |
| Contract features | Contract type | Commitment strength |
| Service usage | InternetService, TechSupport | Customer engagement |
| Payment behavior | PaymentMethod | Billing risk indicators |

### Feature Selection
Used feature importance analysis to:
- Remove low-value variables
- Improve model efficiency
- Reduce noise
- Increase interpretability

Feature selection ultimately improved Random Forest performance.

---

## 5. Model Training & Comparison

Trained and evaluated multiple classification models:

| Model Type | Purpose |
|---|---|
| Logistic Regression | Linear baseline |
| Decision Tree | Interpretable non-linear model |
| Random Forest | Ensemble learning |
| Gradient Boosting | Sequential boosting |
| AdaBoost | Weak learner boosting |
| XGBoost | Optimized gradient boosting |
| Artificial Neural Network (ANN) | Deep learning comparison |

Each model was evaluated using:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

---

## 6. Threshold Optimization

Rather than using the default 0.50 classification threshold, threshold tuning was performed to optimize business-oriented performance tradeoffs.

### Why Threshold Tuning Matters
For churn prediction:
- Higher recall captures more potential churners
- Lower false negatives reduce missed retention opportunities
- Precision-recall tradeoffs directly impact marketing costs

This makes the project more realistic than standard classification workflows.

---

## 7. Artificial Neural Network (ANN)

Implemented a deep learning model using TensorFlow/Keras.

### ANN Performance

| Metric | Score |
|---|---|
| Accuracy | 79.18% |
| ROC-AUC | 0.830 |

The ANN achieved the highest overall accuracy while remaining competitive in ROC-AUC performance.

---

## 8. Explainability & Business Insights

Used explainability techniques and feature importance analysis to interpret model decisions.

### Key Drivers of Churn
- Month-to-month contracts
- Short tenure
- High monthly charges
- Lack of tech support
- Fiber optic internet service

### Business Interpretation
These findings suggest that:
- Customer retention programs should target early-stage subscribers
- Long-term contracts improve retention
- Support services reduce churn risk
- High-cost customers may require proactive engagement

---

# 🏆 Final Results Summary

## Best Traditional ML Model

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest + Feature Selection | 77.68% | 56.3% | 71.9% | 0.631 | 🏆 0.834 |

## ANN Performance

| Model | Accuracy | ROC-AUC |
|---|---|---|
| Artificial Neural Network | 79.18% | 0.830 |

### Performance Interpretation
- ROC-AUC above 0.83 indicates strong classification capability
- Recall-focused optimization improved churn detection
- Results remained realistic and business-relevant without overfitting

---

# 🔑 Key Insights for Production

- Recall matters more than accuracy in churn prediction
- Threshold optimization significantly impacts business outcomes
- Ensemble models outperform simpler baselines
- Feature selection improves both performance and interpretability
- Explainability is critical for stakeholder trust and retention strategy design
- Imbalance handling meaningfully improves minority-class detection

---

# 🛠️ Tech Stack

## Programming Language
- Python 3

## Machine Learning & Data Science
- pandas
- NumPy
- scikit-learn
- XGBoost
- TensorFlow / Keras
- imbalanced-learn

## Visualization
- matplotlib
- seaborn

## Development Environment
- Jupyter Notebook
- Google Colab

---

# 🚀 Reproducing the Results

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/Telco-Customer-Churn-Prediction.git

# 2. Navigate into the project folder
cd Telco-Customer-Churn-Prediction

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the notebook
jupyter notebook
```

Open:

```bash
Telco_Customer_Churn_Prediction.ipynb
```

---

# 📈 Future Improvements

Potential next steps:
- Deploy the model as a web application
- Build an interactive Power BI/Tableau dashboard
- Add SHAP explainability visualizations
- Implement real-time prediction APIs
- Experiment with transformer/tabular deep learning models
- Create customer retention recommendation systems

---

# 🎓 What I Learned

- Accuracy alone is misleading for imbalanced classification problems
- Threshold tuning can be as important as model selection
- Feature engineering often matters more than algorithm complexity
- Explainability transforms ML models into actionable business tools
- Ensemble methods provide strong performance for structured tabular data
- Real-world ML requires balancing predictive power with interpretability

---

# 📝 License

MIT License — free to use, modify, and learn from.

---

# 🙋 Contact

Built by @Suav00

Open to feedback, collaboration, and conversations about:
- Machine Learning
- Predictive Analytics
- Explainable AI
- Customer Analytics
- Data Science Projects
