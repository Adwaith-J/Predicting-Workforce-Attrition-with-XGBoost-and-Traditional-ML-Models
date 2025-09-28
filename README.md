## Employee Attrition Prediction 🚀

This project analyzes employee performance and retention data to predict **attrition risk** (whether an employee will leave).  
We use multiple machine learning models — **XGBoost, Random Forest, and Support Vector Machine (SVM)** — and compare them on:

- 🔎 Accuracy & performance  
- ⚡ Training time (GPU-accelerated for XGBoost)  
- 📊 Explainability of predictions  

### Dataset
Contains employee demographic, work-related, and performance factors such as:  
- Age, Department, Years of Experience  
- Monthly Working Hours, Training Hours per Year  
- Performance Rating, Job Satisfaction Level  
- Promotion in Last 2 Years, Attrition (Yes/No)

### Features
- Hyperparameter tuning with GridSearchCV / RandomizedSearchCV  
- GPU acceleration for XGBoost (RTX 4050)  
- Comparison across ML models  
- Preprocessing pipeline (scaling + one-hot encoding)  

---
