# Architecture & Deployment Notes

This document preserves details from the earlier README.

---

# Capstone with AWS SageMaker Deployment

This project trains a Salary prediction model (from YearsExperience) and can optionally deploy it to **AWS SageMaker**.

## Files
- `train.py` — Train and evaluate models. Use `--deploy` to push best model to SageMaker directly.
- `deploy.py` — Standalone deployment script. Useful for CI/CD or controlled release.
- `inference.py` — Inference entry point for SageMaker (loads model, parses JSON, predicts).

## Usage

### Train only
```bash
python train.py
```

### Train + auto-deploy
```bash
python train.py --deploy --role-arn <IAM_ROLE_ARN> --bucket <S3_BUCKET> --region us-east-1
```

### Deploy separately
```bash
python deploy.py --model-path artifacts/model --model-name capstone-salary \
  --role-arn <IAM_ROLE_ARN> --bucket <S3_BUCKET> --region us-east-1
```

After deployment, a SageMaker endpoint named `<model-name>-endpoint` is created.

## Requirements
- AWS credentials configured (`aws configure`)
- S3 bucket available
- IAM role ARN with SageMaker permissions
- Python deps: `mlflow scikit-learn sagemaker boto3 joblib`

## Staging → Production Promotion (GitHub Actions)
This repo includes `.github/workflows/mlops.yml` with a **two-step deployment**:

1. **deploy_staging** (environment: `staging`) — manual trigger via *Run workflow*.
2. **promote_prod** (environment: `production`) — runs **after staging**; requires approval if you set environment protection on `production` in GitHub.

Both steps use the same trained artifact but deploy to separate endpoints:
- `capstone-salary-staging`
- `capstone-salary-prod`

To enable approvals, go to **Repo → Settings → Environments → production → Required reviewers**.



## System Architecture Diagram

```mermaid
flowchart LR
    subgraph Local[Local Development]
        A[train.py] --> B[MLflow Tracking]
        A --> C[artifacts/model/model.joblib]
    end

    subgraph AWS[AWS Cloud]
        C --> S3[(S3 Bucket)]
        S3 --> SM_Model[SageMaker Model]
        SM_Model --> Staging[Endpoint: capstone-salary-staging]
        Staging -->|Approved| Prod[Endpoint: capstone-salary-prod]
    end

    B -->|Metrics, Artifacts| MLUI[MLflow UI]
```
