# Fraud Detection with Python (Structured Data)

This project demonstrates how to detect fraudulent credit card transactions using **machine learning**.  
The dataset is highly imbalanced, with fraud cases being less than 1% of the data.

## 🔎 Dataset
- Credit Card Fraud Detection Dataset: [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## ⚙️ Workflow
1. **Exploratory Data Analysis (EDA)**
   - Fraud vs Non-fraud distribution
2. **Data Preprocessing**
   - Scaling features
   - Train-test split
3. **Model Training**
   - Random Forest (baseline)
4. **Evaluation**
   - Confusion Matrix
   - Classification Report
   - ROC Curve & AUC

## 📊 Results
- Fraud cases percentage: ~0.17% of total transactions
- Random Forest achieved **AUC > 0.98**

## 🚀 How to Run
```bash
pip install -r requirements.txt
python src/fraud_detection.py
