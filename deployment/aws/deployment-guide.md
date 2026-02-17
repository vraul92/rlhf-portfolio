# AWS Deployment Guide for RLHF Projects

This guide covers deploying RLHF training services to AWS using ECS (Elastic Container Service) with Fargate and EC2 GPU instances.

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Prerequisites](#prerequisites)
3. [Infrastructure Setup](#infrastructure-setup)
4. [Deployment Options](#deployment-options)
5. [Monitoring and Logging](#monitoring-and-logging)
6. [Cost Optimization](#cost-optimization)
7. [Troubleshooting](#troubleshooting)

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                            AWS Cloud                                 │
│                                                                      │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────────┐   │
│  │   Route 53  │───▶│  CloudFront  │───▶│  Application Load    │   │
│  │   (DNS)     │    │   (CDN)      │    │  Balancer (ALB)      │   │
│  └─────────────┘    └──────────────┘    └──────────┬───────────┘   │
│                                                     │                │
│                     ┌───────────────────────────────┘                │
│                     │                                                │
│  ┌──────────────────┼──────────────────────────────────────────┐    │
│  │                  ▼                                          │    │
│  │  ┌─────────────────────────────────────────────────────┐   │    │
│  │  │              ECS Cluster                            │   │    │
│  │  │                                                      │   │    │
│  │  │  ┌───────────────┐  ┌───────────────┐  ┌─────────┐  │   │    │
│  │  │  │ DPO Service   │  │  CAI Service  │  │ RLHF    │  │   │    │
│  │  │  │ (Fargate/EC2) │  │ (Fargate/EC2) │  │ Service │  │   │    │
│  │  │  └───────┬───────┘  └───────┬───────┘  └────┬────┘  │   │    │
│  │  │          │                  │               │       │   │    │
│  │  │          └──────────────────┼───────────────┘       │   │    │
│  │  │                             │                       │   │    │
│  │  │                    ┌────────┴────────┐              │   │    │
│  │  │                    │  EFS (Shared)   │              │   │    │
│  │  │                    │  - Models       │              │   │    │
│  │  │                    │  - Data         │              │   │    │
│  │  │                    │  - Checkpoints  │              │   │    │
│  │  │                    └─────────────────┘              │   │    │
│  │  └─────────────────────────────────────────────────────┘   │    │
│  └─────────────────────────────────────────────────────────────┘    │
│                                                                     │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  Supporting Services                                        │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────┐   │   │
│  │  │   ECR    │ │  S3      │ │  RDS     │ │CloudWatch    │   │   │
│  │  │(Registry)│ │(Backups) │ │(Metadata)│ │(Monitoring)  │   │   │
│  │  └──────────┘ └──────────┘ └──────────┘ └──────────────┘   │   │
│  └─────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘
```

## Prerequisites

### AWS CLI Setup

```bash
# Install AWS CLI
pip install awscli

# Configure credentials
aws configure
# Enter your AWS Access Key ID
# Enter your AWS Secret Access Key
# Enter your default region (e.g., us-east-1)
# Enter your output format (json)
```

### Required AWS Resources

- AWS Account with appropriate limits:
  - EC2 vCPU limit for GPU instances (g4dn.xlarge or higher)
  - ECS service limits
- IAM user/role with permissions for:
  - ECS, ECR, EC2, VPC, IAM, CloudWatch, S3, EFS

### Local Tools

```bash
# Install Terraform
brew install terraform  # macOS
# or
apt-get install terraform  # Ubuntu

# Install Docker
# Follow official Docker installation guide

# Install kubectl (for EKS option)
brew install kubectl
```

## Infrastructure Setup

### Option 1: Terraform (Recommended)

```bash
cd deployment/aws/terraform

# Initialize Terraform
terraform init

# Review the plan
terraform plan -var="environment=production"

# Apply the infrastructure
terraform apply -var="environment=production"
```

### Option 2: AWS Console (Manual)

#### Step 1: Create VPC and Networking

```bash
# Use the AWS Console or CLI to create:
# - VPC with public and private subnets
# - Internet Gateway
# - NAT Gateway
# - Route tables
```

#### Step 2: Create ECS Cluster

```bash
# Create ECS cluster with container insights
aws ecs create-cluster \
    --cluster-name rlhf-cluster \
    --settings name=containerInsights,value=enabled \
    --capacity-providers FARGATE FARGATE_SPOT EC2 \
    --default-capacity-provider-strategy \
        capacityProvider=FARGATE,weight=1,base=1 \
        capacityProvider=FARGATE_SPOT,weight=4
```

#### Step 3: Create ECR Repositories

```bash
# Create repositories for each service
aws ecr create-repository --repository-name rlhf/dpo
aws ecr create-repository --repository-name rlhf/cai
aws ecr create-repository --repository-name rlhf/full-rlhf

# Login to ECR
aws ecr get-login-password | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com
```

#### Step 4: Create EFS for Shared Storage

```bash
# Create EFS file system
aws efs create-file-system \
    --performance-mode generalPurpose \
    --throughput-mode bursting \
    --encrypted \
    --tags Key=Name,Value=rlhf-efs

# Create mount targets in each subnet
aws efs create-mount-target \
    --file-system-id <efs-id> \
    --subnet-id <subnet-id> \
    --security-groups <security-group-id>
```

## Deployment Options

### Option A: Fargate (CPU-Only Training)

Best for: Inference, preprocessing, light training

```bash
# Register task definition
aws ecs register-task-definition --cli-input-json file://fargate-task-def.json

# Create service
aws ecs create-service \
    --cluster rlhf-cluster \
    --service-name dpo-service \
    --task-definition rlhf-dpo:1 \
    --desired-count 1 \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[<subnet-id>],securityGroups=[<sg-id>],assignPublicIp=ENABLED}"
```

### Option B: EC2 GPU Instances (Training)

Best for: Full model training with GPU acceleration

```bash
# Create GPU-enabled EC2 Auto Scaling Group
aws autoscaling create-auto-scaling-group \
    --auto-scaling-group-name rlhf-gpu-asg \
    --launch-template LaunchTemplateId=<lt-id> \
    --min-size 0 \
    --max-size 4 \
    --desired-capacity 1 \
    --vpc-zone-identifier <subnet-id>

# Register EC2 task definition with GPU support
aws ecs register-task-definition --cli-input-json file://ec2-gpu-task-def.json
```

### Option C: SageMaker (Managed Training)

Best for: Large-scale training with managed infrastructure

```python
# deploy_sagemaker.py
import sagemaker
from sagemaker.pytorch import PyTorch

estimator = PyTorch(
    entry_point='train.py',
    source_dir='dpo_project',
    role=sagemaker.get_execution_role(),
    instance_type='ml.p3.2xlarge',
    instance_count=1,
    framework_version='2.0.0',
    py_version='py310',
    hyperparameters={
        'epochs': 3,
        'batch_size': 4,
        'learning_rate': 5e-5
    }
)

estimator.fit('s3://your-bucket/training-data/')
```

## Monitoring and Logging

### CloudWatch Logs

```bash
# View logs
aws logs tail /ecs/rlhf-dpo --follow

# Create log groups
aws logs create-log-group --log-group-name /ecs/rlhf-dpo
aws logs create-log-group --log-group-name /ecs/rlhf-cai
aws logs create-log-group --log-group-name /ecs/rlhf-full
```

### CloudWatch Alarms

```bash
# Create CPU utilization alarm
aws cloudwatch put-metric-alarm \
    --alarm-name rlhf-high-cpu \
    --alarm-description "Alarm when CPU exceeds 80%" \
    --metric-name CPUUtilization \
    --namespace AWS/ECS \
    --statistic Average \
    --period 300 \
    --threshold 80 \
    --comparison-operator GreaterThanThreshold \
    --dimensions Name=ClusterName,Value=rlhf-cluster
```

### Container Insights

Enable Container Insights for detailed monitoring:

```bash
aws ecs update-cluster-settings \
    --cluster rlhf-cluster \
    --settings name=containerInsights,value=enabled
```

## Cost Optimization

### Spot Instances

```bash
# Use Fargate Spot for non-critical workloads
aws ecs create-service \
    --service-name dpo-service-spot \
    --capacity-provider-strategies \
        capacityProvider=FARGATE_SPOT,weight=1
```

### Auto Scaling

```bash
# Configure auto-scaling based on GPU utilization
aws application-autoscaling register-scalable-target \
    --service-namespace ecs \
    --resource-id service/rlhf-cluster/dpo-service \
    --scalable-dimension ecs:service:DesiredCount \
    --min-capacity 0 \
    --max-capacity 4

aws application-autoscaling put-scaling-policy \
    --policy-name gpu-utilization-scaling \
    --service-namespace ecs \
    --resource-id service/rlhf-cluster/dpo-service \
    --scalable-dimension ecs:service:DesiredCount \
    --policy-type TargetTrackingScaling \
    --target-tracking-scaling-policy-configuration file://scaling-policy.json
```

### Cost Estimates

| Component | Instance Type | Monthly Cost (approx) |
|-----------|--------------|----------------------|
| Inference | Fargate (2 vCPU, 4GB) | $50-100 |
| Training | g4dn.xlarge (Spot) | $150-400 |
| Training | g4dn.xlarge (On-Demand) | $500-800 |
| Storage | EFS (100GB) | $30 |
| Logs | CloudWatch | $10-50 |

## Troubleshooting

### Common Issues

#### 1. GPU Not Found

```bash
# Check NVIDIA driver
nvidia-smi

# Verify container can see GPU
docker run --rm --gpus all nvidia/cuda:12.0-base nvidia-smi
```

#### 2. Out of Memory

```bash
# Monitor memory usage
aws cloudwatch get-metric-statistics \
    --namespace AWS/ECS \
    --metric-name MemoryUtilization \
    --dimensions Name=ClusterName,Value=rlhf-cluster \
    --start-time 2024-01-01T00:00:00Z \
    --end-time 2024-01-02T00:00:00Z \
    --period 3600 \
    --statistics Average
```

#### 3. Task Stuck in PENDING

```bash
# Check service events
aws ecs describe-services \
    --cluster rlhf-cluster \
    --services dpo-service \
    --query 'services[0].events[:5]'
```

### Debugging Commands

```bash
# SSH into EC2 instance
aws ssm start-session --target <instance-id>

# Check container logs
docker logs <container-id>

# Exec into running container
docker exec -it <container-id> /bin/bash
```

## Security Best Practices

1. **Use IAM Roles for Tasks** instead of hardcoding credentials
2. **Enable VPC Flow Logs** for network monitoring
3. **Use AWS Secrets Manager** for sensitive data
4. **Enable ECR Image Scanning** for vulnerabilities
5. **Use Security Groups** to restrict traffic

## Cleanup

```bash
# Delete services
aws ecs update-service --cluster rlhf-cluster --service dpo-service --desired-count 0
aws ecs delete-service --cluster rlhf-cluster --service dpo-service

# Delete cluster
aws ecs delete-cluster --cluster rlhf-cluster

# Destroy Terraform infrastructure
cd deployment/aws/terraform
terraform destroy
```

## Additional Resources

- [AWS ECS Documentation](https://docs.aws.amazon.com/ecs/)
- [AWS Deep Learning Containers](https://docs.aws.amazon.com/deep-learning-containers/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
