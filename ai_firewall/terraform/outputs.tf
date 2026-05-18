# Read these after `terraform apply`. Public IPs change on each apply
# because there are no Elastic IPs.

output "firewall_ip" {
  value = aws_instance.ai-firewall.public_ip
}

output "observability_ip" {
  value = aws_instance.observability.public_ip
}

output "ssh_firewall" {
  value = "ssh -i ~/.ssh/ai-firewall-key ubuntu@${aws_instance.ai-firewall.public_ip}"
}

output "ssh_observability" {
  value = "ssh -i ~/.ssh/ai-firewall-key ubuntu@${aws_instance.observability.public_ip}"
}

output "grafana_url" {
  value = "http://${aws_instance.observability.public_ip}:3000"
}
