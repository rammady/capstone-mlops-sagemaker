# Capstone: End‑to‑End MLOps — Train, Track, and Deploy to AWS SageMaker

This repository contains a complete, **runnable** capstone project that trains a regression model (predicting **Salary** from **YearsExperience**), tracks experiments with **MLflow**, and **deploys** the best model to **AWS SageMaker** with a **staging → production promotion** via **GitHub Actions**.

## 🔍 What this code does (executive summary)
- **Data & Features**: Loads a small tabular dataset (`YearsExperience`, `Salary`) and splits into features/target.
- **Training & Evaluation**: Trains 3 scikit‑learn models (Linear, Decision Tree, Random Forest), evaluates on a hold‑out set, and selects the **best by test RMSE**.
- **Experiment Tracking**: Logs metrics, artifacts, and the best model to **MLflow**.
- **Artifacts**: Saves the trained model to `artifacts/model/model.joblib`.
- **Deployment**: Uploads the model to S3 and **creates/updates** SageMaker endpoints:
  - `capstone-salary-staging` (manual deploy)
  - `capstone-salary-prod` (promotion after approval)
- **CI/CD**: `.github/workflows/mlops.yml` provides train → deploy_staging → promote_prod with **GitHub Environments** for approvals.

## 📦 Repository Structure
```
.
├─ train.py                 # Train + (optional) --deploy
├─ deploy.py                # Upload to S3 and deploy/update SageMaker endpoint
├─ inference.py             # SageMaker inference handler (model_fn/input_fn/predict_fn)
├─ requirements.txt         # Pinned dependencies
├─ README.md                # You are here — full project explainer
├─ README_deploy.txt        # Short, operator-focused deployment notes
├─ .github/workflows/mlops.yml   # CI/CD: train → staging → prod promotion
└─ (your existing modules: config.py, data.py, features.py, model/... etc.)
```

> Note: This repo expects your existing modules (`config.py`, `data.py`, `features.py`, `model/linear.py`, etc.) as provided in your original capstone. The training and deployment scripts integrate with those directly.

## ▶️ How to Run Locally
```bash
# 1) Install deps
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2) Train (logs to MLflow locally)
python train.py

# 3) (Optional) View MLflow UI
mlflow ui --backend-store-uri file:./mlruns
```

## ☁️ Deploy to SageMaker (manual)
```bash
# Configure AWS CLI first: aws configure
python deploy.py   --model-path artifacts/model   --model-name capstone-salary   --endpoint-name capstone-salary-staging   --role-arn <IAM_ROLE_ARN>   --bucket <S3_BUCKET>   --region us-east-1
```

## 🚀 CI/CD (GitHub Actions)
- On push to `main`, the workflow **trains** and uploads the model artifact.
- Use **Run workflow** (manual) to:
  1) **deploy_staging** → creates/updates `capstone-salary-staging`
  2) **promote_prod** → after approval (GitHub Environments) deploys to `capstone-salary-prod`

Add Action secrets:
- `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `SAGEMAKER_ROLE_ARN`, `S3_BUCKET`

## 📊 Model Interface
- **Input**: JSON list of records with `YearsExperience`  
  Example:
  ```json
  [{ "YearsExperience": 5.0 }, { "YearsExperience": 8.2 }]
  ```
- **Output**: JSON list of predicted `Salary` values.

## 🔐 Security & Cost Notes
- Endpoints incur ongoing AWS cost; stop/delete when not needed.
- Use minimal instance types (e.g., `ml.t2.medium`) for demos.
- Protect production via **environment approvals** and IAM least privilege.

## ✅ Capstone Submission Tip
This `README.md` serves as the **single source of truth** explaining exactly what the code does, how to run it, and how it’s engineered for production realism (MLflow, CI/CD, staging→prod). Submit this file alongside your code repository/ZIP.
