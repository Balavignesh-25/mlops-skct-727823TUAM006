# 🧠 Breast Cancer Tumor Classification using MLOps

## 📌 Overview
This project demonstrates an end-to-end **MLOps pipeline** for breast cancer tumor classification using machine learning models.  
It includes **data preprocessing, model training, evaluation, experiment tracking, and Azure ML pipeline deployment**.

---

## 🎯 Objective
To build and deploy a machine learning pipeline that classifies tumors as:
- **Malignant (0)**
- **Benign (1)**

---

## 📊 Dataset
- Source: `sklearn.datasets.load_breast_cancer`
- Total Samples: **569**
- Features: **30 numerical features**
- Target Classes:
  - 0 → Malignant
  - 1 → Benign

---

## ⚙️ Models Used
- Logistic Regression
- Random Forest
- Support Vector Machine (SVM)

---

## 📈 Results Summary

| Model               | F1 Score | ROC-AUC | Precision | Recall |
|--------------------|---------|--------|----------|--------|
| Logistic Regression| 0.9861  | 0.9954 | 0.9861   | 0.9861 |
| Random Forest      | 0.9655  | 0.9947 | 0.9589   | 0.9722 |
| SVM                | 0.9861  | 0.9967 | 0.9861   | 0.9861 |

👉 **Best Model:** Logistic Regression / SVM (based on F1 Score)

---

## 🔄 MLOps Pipeline

The pipeline consists of 3 main stages:

1. **Data Preparation**
   - Train-test split
   - Data preprocessing

2. **Model Training**
   - Train multiple models
   - Log experiments using MLflow

3. **Evaluation**
   - Evaluate model performance
   - Compare metrics

---

## ☁️ Azure ML Pipeline

- Created using **Azure Machine Learning**
- Compute: CPU Cluster
- Pipeline Steps:
  - data_prep → train → evaluate

👉 Pipeline executed successfully in Azure ML Studio

---

## 📦 Project Structure

```
mlops-breast-cancer/
│
├── code/
│   ├── data_prep.py
│   ├── train_pipeline.py
│   ├── evaluate.py
│   ├── training.py
│   ├── pipeline_727823TUAM006.yml
│
├── notebooks/
│   └── eda.ipynb
│
├── screenshots/
│   ├── mlflow_runs.png
│   └── azure_pipeline_run.png
│
├── report/
│   └── report.pdf
│
├── requirements.txt
├── submission_form.txt
└── README.md
```

---

## 🧪 Experiment Tracking (MLflow)

- Total Runs: **12**
- Best Run ID:
```
3d97af25ec254e9faa455efff1f361a6
```

---

## 🚀 Azure Pipeline Run

- Pipeline Run ID:
```
teal_circle_krp4n9mz58
```

---

## ⚠️ Challenges Faced

### Issue:
Azure CLI not recognized in VS Code terminal  

### Solution:
- Added Azure CLI to system PATH  
- Restarted terminal  
- Used `az login --use-device-code`  

---

## 📌 Requirements

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run Locally

```bash
cd code
python data_prep.py --output_train_data train.csv --output_test_data test.csv
python train_pipeline.py --train_data train.csv --output_model model.pkl
python evaluate.py --test_data test.csv --model_path model.pkl
```

---

## 👨‍💻 Author

**Name:** Bala Vignesh N
**Roll Number:** 727823TUAM006

---

## 📎 Conclusion

This project demonstrates:

* End-to-end ML pipeline
* Experiment tracking with MLflow
* Cloud deployment using Azure ML
* Reproducible MLOps workflow

---

🔥 *This project showcases practical implementation of MLOps concepts from development to deployment.*
