import argparse
import boto3
import sagemaker
from sagemaker.sklearn.model import SKLearnModel

def deploy_to_sagemaker(
    model_path: str,
    model_name: str,
    role_arn: str,
    bucket: str,
    region: str = "us-east-1",
    endpoint_name: str | None = None,
    instance_type: str = "ml.t2.medium",
    framework_version: str = "1.2-1",
):
    """Upload model artifacts to S3 and create/update a SageMaker endpoint.

    If an endpoint with the same name exists, it will be **updated** in-place.
    """
    session = boto3.session.Session(region_name=region)
    sm_session = sagemaker.Session(session)

    # Upload model directory (expects model.joblib inside)
    prefix = f"{model_name}/model"
    s3_model_path = sm_session.upload_data(path=model_path, bucket=bucket, key_prefix=prefix)
    print(f"Model uploaded to: {s3_model_path}")

    # Create SKLearn model object
    sklearn_model = SKLearnModel(
        model_data=s3_model_path,
        role=role_arn,
        framework_version=framework_version,
        entry_point="inference.py",
        sagemaker_session=sm_session,
        name=f"{model_name}-sklearn",
    )

    # Endpoint name defaults
    if endpoint_name is None:
        endpoint_name = f"{model_name}-endpoint"

    # Deploy or update endpoint in-place
    predictor = sklearn_model.deploy(
        initial_instance_count=1,
        instance_type=instance_type,
        endpoint_name=endpoint_name,
        update_endpoint=True,   # IMPORTANT: update if exists
        wait=True,
    )
    print(f"Deployed/Updated endpoint: {endpoint_name}")
    return predictor

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="artifacts/model", help="Path to trained model dir (contains model.joblib)")
    parser.add_argument("--model-name", type=str, required=True, help="Logical model name (used for S3 prefix & endpoint default)")
    parser.add_argument("--role-arn", type=str, required=True, help="IAM role ARN with SageMaker permissions")
    parser.add_argument("--bucket", type=str, required=True, help="S3 bucket for artifacts")
    parser.add_argument("--region", type=str, default="us-east-1", help="AWS region")
    parser.add_argument("--endpoint-name", type=str, default=None, help="Override endpoint name (e.g., capstone-salary-staging)")
    parser.add_argument("--instance-type", type=str, default="ml.t2.medium", help="SageMaker instance type")
    parser.add_argument("--framework-version", type=str, default="1.2-1", help="SageMaker SKLearn framework version (e.g., 1.2-1)")
    args = parser.parse_args()

    deploy_to_sagemaker(
        model_path=args.model_path,
        model_name=args.model_name,
        role_arn=args.role_arn,
        bucket=args.bucket,
        region=args.region,
        endpoint_name=args.endpoint_name,
        instance_type=args.instance_type,
        framework_version=args.framework_version,
    )
