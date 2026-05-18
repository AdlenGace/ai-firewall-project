# Three inputs only. operator_cidr and operator_ssh_public_key have no
# defaults — Terraform will prompt or error if they're not in tfvars.

variable "aws_region" {
  description = "AWS region. Default eu-west-1 (Ireland) for free-tier."
  type        = string
  default     = "eu-west-1"
}

variable "operator_cidr" {
  description = "CIDR allowed for SSH and Grafana (e.g. 203.0.113.42/32). Don't use 0.0.0.0/0."
  type        = string
}

variable "operator_ssh_public_key" {
  description = "Contents of your SSH public key (paste from ~/.ssh/id_ed25519.pub)."
  type        = string
}

