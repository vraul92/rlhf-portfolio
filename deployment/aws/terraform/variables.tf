variable "environment" {
  description = "Environment name (dev, staging, production)"
  type        = string
  default     = "dev"
}

variable "aws_region" {
  description = "AWS region"
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "CIDR block for VPC"
  type        = string
  default     = "10.0.0.0/16"
}

variable "availability_zones" {
  description = "List of availability zones"
  type        = list(string)
  default     = ["us-east-1a", "us-east-1b", "us-east-1c"]
}

variable "ecs_instance_type" {
  description = "EC2 instance type for ECS GPU instances"
  type        = string
  default     = "g4dn.xlarge"
}

variable "desired_capacity" {
  description = "Desired number of ECS instances"
  type        = number
  default     = 1
}

variable "min_size" {
  description = "Minimum number of ECS instances"
  type        = number
  default     = 0
}

variable "max_size" {
  description = "Maximum number of ECS instances"
  type        = number
  default     = 4
}

variable "container_images" {
  description = "Container images for each service"
  type        = map(string)
  default = {
    dpo  = "rlhf/dpo:latest"
    cai  = "rlhf/cai:latest"
    rlhf = "rlhf/full-rlhf:latest"
  }
}

variable "wandb_api_key" {
  description = "Weights & Biases API key"
  type        = string
  sensitive   = true
  default     = ""
}

variable "hf_token" {
  description = "HuggingFace API token"
  type        = string
  sensitive   = true
  default     = ""
}
