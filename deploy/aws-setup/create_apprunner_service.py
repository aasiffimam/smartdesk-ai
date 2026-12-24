"""One-off script to create the SmartDesk AI App Runner service via boto3.

The AWS CLI installed on this machine (2.0.30) predates App Runner and
cannot be upgraded here without admin rights, so this calls the same
CreateService API directly through boto3 instead.
"""
import json
import boto3

session = boto3.Session(profile_name="smartdesk-new", region_name="us-east-1")
client = session.client("apprunner")

ACCOUNT_ID = "524626677709"
REGION = "us-east-1"

response = client.create_service(
    ServiceName="smartdesk-ai",
    SourceConfiguration={
        "AuthenticationConfiguration": {
            "AccessRoleArn": f"arn:aws:iam::{ACCOUNT_ID}:role/smartdesk-ai-apprunner-ecr-role",
        },
        "AutoDeploymentsEnabled": False,
        "ImageRepository": {
            "ImageIdentifier": f"{ACCOUNT_ID}.dkr.ecr.{REGION}.amazonaws.com/smartdesk-ai:latest",
            "ImageRepositoryType": "ECR",
            "ImageConfiguration": {
                "Port": "8000",
                "RuntimeEnvironmentSecrets": {
                    name: f"arn:aws:ssm:{REGION}:{ACCOUNT_ID}:parameter/smartdesk-ai/{name}"
                    for name in [
                        "OPENAI_API_KEY",
                        "JIRA_BASE_URL",
                        "JIRA_EMAIL",
                        "JIRA_API_TOKEN",
                        "JIRA_PROJECT_KEY",
                        "JIRA_ISSUE_TYPE",
                    ]
                },
            },
        },
    },
    InstanceConfiguration={
        "Cpu": "1 vCPU",
        "Memory": "2 GB",
        "InstanceRoleArn": f"arn:aws:iam::{ACCOUNT_ID}:role/smartdesk-ai-apprunner-instance-role",
    },
)

print(json.dumps(response["Service"], indent=2, default=str))
