import argparse
from pathlib import Path
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from config import settings
from data import load_dataset
from features import split_xy
from model import linear, decision_tree, random_forest

from deploy import deploy_to_sagemaker

def eval_split(model, Xs, ys, prefix):
    preds = model.predict(Xs)
    mae = mean_absolute_error(ys, preds)
    rmse = mean_squared_error(ys, preds, squared=False)
    r2 = r2_score(ys, preds)
    return {f"{prefix}_mae": mae, f"{prefix}_rmse": rmse, f"{prefix}_r2": r2}

def main(args):
    df = load_dataset()
    X, y = split_xy(df)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=settings.test_size, random_state=settings.random_state
    )

    # Candidate models
    candidates = {
        "linear": linear.build(),
        "decision_tree": decision_tree.build(random_state=settings.random_state),
        "random_forest": random_forest.build(n_estimators=200, random_state=settings.random_state),
    }

    mlflow.set_tracking_uri(settings.tracking_uri)
    mlflow.set_experiment(settings.experiment_name)

    best_model = None
    best_rmse = float("inf")
    best_name = None

    with mlflow.start_run(run_name="training") as run:
        for name, model in candidates.items():
            with mlflow.start_run(run_name=f"fit_{name}", nested=True):
                model.fit(X_tr, y_tr)
                tr_metrics = eval_split(model, X_tr, y_tr, "train")
                te_metrics = eval_split(model, X_te, y_te, "test")
                mlflow.log_params({"model": name})
                mlflow.log_metrics(tr_metrics | te_metrics)

                if te_metrics["test_rmse"] < best_rmse:
                    best_rmse = te_metrics["test_rmse"]
                    best_model = model
                    best_name = name

        out_dir = Path(settings.artifacts_dir) / "model"
        out_dir.mkdir(parents=True, exist_ok=True)
        model_path = out_dir / "model.joblib"
        import joblib
        joblib.dump(best_model, model_path)

        mlflow.sklearn.log_model(
            sk_model=best_model,
            artifact_path="model_best",
            signature=infer_signature(X_tr, best_model.predict(X_tr)),
            input_example=X_tr.head(3),
            registered_model_name=(settings.registered_name if settings.register else None),
        )
        print(f"Best model: {best_name}, RMSE={best_rmse:.3f}")

    # Optional deploy
    if args.deploy:
        if not args.role_arn or not args.bucket:
            raise ValueError("--role-arn and --bucket required for deployment")
        deploy_to_sagemaker(
            model_path=str(out_dir),
            model_name=best_name,
            role_arn=args.role_arn,
            bucket=args.bucket,
            region=args.region,
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--deploy", action="store_true", help="Deploy model to SageMaker after training")
    parser.add_argument("--role-arn", type=str, help="IAM role ARN for SageMaker")
    parser.add_argument("--bucket", type=str, help="S3 bucket for model artifacts")
    parser.add_argument("--region", type=str, default="us-east-1", help="AWS region")
    args = parser.parse_args()
    main(args)
