#!/bin/bash

echo "🚀 Starting Real-Time DDoS Detection System..."
echo "================================================"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

# Check if required model files exist
if [ ! -f "btp/models/best_cnn_crps_model.h5" ]; then
    echo "❌ Model file not found: btp/models/best_cnn_crps_model.h5"
    echo "Please ensure your trained model is in the correct location."
    exit 1
fi

if [ ! -f "btp/processed_data/metadata.json" ]; then
    echo "❌ Metadata file not found: btp/processed_data/metadata.json"
    echo "Please ensure your preprocessed data is in the correct location."
    exit 1
fi

echo "✅ Prerequisites check passed"
echo ""

# Build and start services
echo "🔨 Building and starting services..."
docker-compose up --build -d

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 30

# Check service health
echo "🔍 Checking service health..."
echo ""

# Check Central Server
if curl -s http://localhost:8000/health > /dev/null; then
    echo "✅ Central Server (http://localhost:8000) - Running"
else
    echo "❌ Central Server - Not responding"
fi

# Check Fog Nodes
for i in {1..3}; do
    port=$((8000 + i))
    if curl -s http://localhost:$port/health > /dev/null; then
        echo "✅ Fog Node $i (http://localhost:$port) - Running"
    else
        echo "❌ Fog Node $i - Not responding"
    fi
done

# Check Prometheus
if curl -s http://localhost:9090/-/healthy > /dev/null; then
    echo "✅ Prometheus (http://localhost:9090) - Running"
else
    echo "❌ Prometheus - Not responding"
fi

# Check Grafana
if curl -s http://localhost:3000/api/health > /dev/null; then
    echo "✅ Grafana (http://localhost:3000) - Running"
else
    echo "❌ Grafana - Not responding"
fi

echo ""
echo "🎉 System startup complete!"
echo ""
echo "📊 Access Points:"
echo "   • Central Server API: http://localhost:8000"
echo "   • Fog Node 1: http://localhost:8001"
echo "   • Fog Node 2: http://localhost:8002"
echo "   • Fog Node 3: http://localhost:8003"
echo "   • Prometheus: http://localhost:9090"
echo "   • Grafana Dashboard: http://localhost:3000 (admin/admin)"
echo ""
echo "📈 The traffic simulator will start generating network flows in ~30 seconds"
echo "📱 Monitor the system through the Grafana dashboard for real-time metrics"
echo ""
echo "🛑 To stop the system: docker-compose down"
echo "📋 To view logs: docker-compose logs -f [service-name]"
