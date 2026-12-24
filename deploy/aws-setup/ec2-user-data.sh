#!/bin/bash
set -e
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y docker.io
systemctl enable --now docker
snap install aws-cli --classic

REGION=us-east-1
ECR_URI=524626677709.dkr.ecr.us-east-1.amazonaws.com/smartdesk-ai

aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$ECR_URI"
docker pull "$ECR_URI:latest"

OPENAI_API_KEY=$(aws ssm get-parameter --name /smartdesk-ai/OPENAI_API_KEY --with-decryption --region "$REGION" --query Parameter.Value --output text)
JIRA_BASE_URL=$(aws ssm get-parameter --name /smartdesk-ai/JIRA_BASE_URL --with-decryption --region "$REGION" --query Parameter.Value --output text)
JIRA_EMAIL=$(aws ssm get-parameter --name /smartdesk-ai/JIRA_EMAIL --with-decryption --region "$REGION" --query Parameter.Value --output text)
JIRA_API_TOKEN=$(aws ssm get-parameter --name /smartdesk-ai/JIRA_API_TOKEN --with-decryption --region "$REGION" --query Parameter.Value --output text)
JIRA_PROJECT_KEY=$(aws ssm get-parameter --name /smartdesk-ai/JIRA_PROJECT_KEY --with-decryption --region "$REGION" --query Parameter.Value --output text)
JIRA_ISSUE_TYPE=$(aws ssm get-parameter --name /smartdesk-ai/JIRA_ISSUE_TYPE --with-decryption --region "$REGION" --query Parameter.Value --output text)

docker run -d --name smartdesk-ai --restart=always -p 8000:8000 \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e JIRA_BASE_URL="$JIRA_BASE_URL" \
  -e JIRA_EMAIL="$JIRA_EMAIL" \
  -e JIRA_API_TOKEN="$JIRA_API_TOKEN" \
  -e JIRA_PROJECT_KEY="$JIRA_PROJECT_KEY" \
  -e JIRA_ISSUE_TYPE="$JIRA_ISSUE_TYPE" \
  "$ECR_URI:latest"
