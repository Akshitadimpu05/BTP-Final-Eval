# Real-Time DDoS Detection in Fog Layer

This project implements a real-time DDoS attack detection system using fog computing architecture with Docker containers, Prometheus monitoring, and Grafana visualization.

## Architecture

- **Central Server**: Aggregates detection results from fog nodes and provides system-wide threat assessment
- **Fog Nodes**: Distributed edge nodes that perform real-time DDoS detection using trained CNN models
- **Traffic Simulator**: Generates realistic network traffic with configurable attack patterns
- **Prometheus**: Collects metrics from all components
- **Grafana**: Provides real-time visualization dashboards

## Prerequisites

- Docker and Docker Compose
- At least 4GB RAM available for containers
- Trained CNN model files in `btp/models/`
- Preprocessed data files in `btp/processed_data/`

## Quick Start

1. **Build and start all services:**
   ```bash
   docker-compose up --build
   ```

2. **Access the services:**
   - Central Server API: http://localhost:8000
   - Fog Node 1: http://localhost:8001
   - Fog Node 2: http://localhost:8002  
   - Fog Node 3: http://localhost:8003
   - Prometheus: http://localhost:9090
   - Grafana: http://localhost:3000 (admin/admin)

3. **Monitor the system:**
   - Open Grafana dashboard at http://localhost:3000
   - Login with username: `admin`, password: `admin`
   - Navigate to the "DDoS Detection Dashboard"

## Services Overview

### Central Server (Port 8000)
- Receives detection reports from fog nodes
- Aggregates threat intelligence
- Provides system-wide statistics
- Exposes Prometheus metrics

**Key Endpoints:**
- `GET /` - Service status
- `POST /fog_report` - Receive fog node reports
- `POST /detect` - Direct detection endpoint
- `GET /status` - System statistics
- `GET /metrics` - Prometheus metrics

### Fog Nodes (Ports 8001-8003)
- Process network flows in real-time
- Perform DDoS detection using CNN models
- Report results to central server
- Load balance detection workload

**Key Endpoints:**
- `GET /` - Node status and statistics
- `POST /process_flow` - Process network flow
- `GET /stats` - Node statistics
- `GET /metrics` - Prometheus metrics

### Traffic Simulator
- Generates realistic network traffic patterns
- Simulates both normal and attack traffic
- Configurable attack probability and intensity
- Distributes traffic across fog nodes

## Model Information

The system uses a CNN-based model trained on the NSL-KDD dataset:
- **Input Shape**: (10, 40) - 10 time steps, 40 features
- **Model Type**: Convolutional Neural Network
- **Features**: 40 network flow features including protocol, service, connection statistics
- **Detection Threshold**: 0.5 confidence score

## Monitoring and Metrics

### Prometheus Metrics
- `ddos_detection_requests_total` - Total detection requests
- `ddos_attacks_detected_total` - Attacks detected by fog node
- `fog_node_processed_flows_total` - Network flows processed
- `fog_node_detection_latency_seconds` - Detection latency
- `current_threat_level` - System-wide threat level (0-1)
- `fog_node_status` - Node health status

### Grafana Dashboard
The dashboard provides real-time visualization of:
- Attack detection rates per fog node
- Current system threat level
- Network flow processing rates
- Detection latency metrics
- Fog node health status

## Configuration

### Environment Variables
- `NODE_ID` - Fog node identifier
- `CENTRAL_SERVER_URL` - Central server endpoint
- `PORT` - Service port number

### Traffic Simulation Patterns
The simulator runs continuous cycles:
1. **Normal Traffic** (5 min): 5 flows/sec, 2% attack rate
2. **High Traffic** (2 min): 15 flows/sec, 5% attack rate  
3. **Attack Period** (1 min): 20 flows/sec, 30% attack rate
4. **Cool Down** (2 min): No traffic

## API Usage Examples

### Process a Network Flow
```bash
curl -X POST "http://localhost:8001/process_flow" \
  -H "Content-Type: application/json" \
  -d '{
    "features": [0.0, 2.0, 1.0, 0.0, 100.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 50.0, 25.0, 0.1, 0.1, 0.0, 0.0, 0.8, 0.2, 0.1, 255.0, 100.0, 0.9, 0.1, 0.5, 0.2, 0.05, 0.05, 0.02, 0.02],
    "source_ip": "192.168.1.100",
    "destination_ip": "10.0.0.1"
  }'
```

### Get System Status
```bash
curl http://localhost:8000/status
```

### Check Fog Node Health
```bash
curl http://localhost:8001/health
```

## Scaling and Deployment

### Adding More Fog Nodes
1. Add new service in `docker-compose.yml`
2. Update Prometheus configuration
3. Restart the system

### Production Deployment
- Use Docker Swarm or Kubernetes for orchestration
- Implement proper security (TLS, authentication)
- Set up persistent storage for metrics
- Configure log aggregation
- Implement alerting rules

## Troubleshooting

### Common Issues
1. **Model Loading Errors**: Ensure model files are present in `btp/models/`
2. **Memory Issues**: Increase Docker memory allocation
3. **Network Connectivity**: Check Docker network configuration
4. **Metrics Not Appearing**: Verify Prometheus scraping configuration

### Logs
View service logs:
```bash
docker-compose logs central-server
docker-compose logs fog-node-1
docker-compose logs traffic-simulator
```

### Health Checks
All services provide health endpoints:
- Central Server: `GET /health`
- Fog Nodes: `GET /health`

## Performance Optimization

- **Model Optimization**: Use TensorFlow Lite for edge deployment
- **Batch Processing**: Process multiple flows simultaneously
- **Caching**: Cache preprocessing components
- **Load Balancing**: Distribute traffic evenly across fog nodes

## Security Considerations

- Implement authentication for API endpoints
- Use TLS for inter-service communication
- Secure model files and preprocessing data
- Monitor for adversarial attacks on the detection system
- Implement rate limiting and DDoS protection for the detection system itself

## Future Enhancements

- Real-time model updates and retraining
- Federated learning across fog nodes
- Advanced attack type classification
- Integration with network security tools
- Mobile fog nodes support
- Edge device deployment optimization
