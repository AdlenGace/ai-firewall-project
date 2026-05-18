#basic installation of prometheus for monitoring
sudo apt update
sudo apt install -y wget tar
wget https://github.com/prometheus/prometheus/releases/latest/download/prometheus-*.linux-amd64.tar.gz
tar xvf prometheus-*.tar.gz
cd prometheus-*
#Move the prometheus and promtool binaries to /usr/local/bin for easy access
sudo mv prometheus /usr/local/bin/
sudo mv promtool /usr/local/bin/

#Create a directory for Prometheus configuration
sudo mkdir /etc/prometheus
sudo cp prometheus.yml /etc/prometheus/

sudo nano /etc/prometheus/prometheus.yml

#config for grafana to scrape metrics from prometheus
sudo apt install -y software-properties-common
sudo apt install -y apt-transport-https
wget -q -O - https://packages.grafana.com/gpg.key | sudo apt-key add -
echo "deb https://packages.grafana.com/oss/deb stable main" | sudo tee -a /etc/apt/sources.list.d/grafana.list
sudo apt update
sudo apt install -y grafana
sudo systemctl start grafana-server
sudo systemctl enable grafana-server


#Example of the config
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']

  - job_name: 'ai-firewall'
    static_configs:
      - targets: ["<EC2-APP-IP>:9100"]
    