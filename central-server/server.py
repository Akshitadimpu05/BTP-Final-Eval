import asyncio
import json
import logging
import pickle
import time
from typing import Dict, List, Optional
from datetime import datetime

import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import tensorflow as tf
from model_loader import load_model_with_compatibility, load_weights_if_available

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Prometheus metrics
detection_requests = Counter('ddos_detection_requests_total', 'Total DDoS detection requests')
detection_latency = Histogram('ddos_detection_latency_seconds', 'DDoS detection latency')
attack_detections = Counter('ddos_attacks_detected_total', 'Total DDoS attacks detected', ['fog_node'])
fog_node_status = Gauge('fog_node_status', 'Fog node status (1=active, 0=inactive)', ['node_id'])
current_threat_level = Gauge('current_threat_level', 'Current threat level (0-1)')

class NetworkFlow(BaseModel):
    features: List[float]
    timestamp: Optional[str] = None
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None

class DetectionResult(BaseModel):
    is_attack: bool
    confidence: float
    attack_type: Optional[str] = None
    timestamp: str
    fog_node_id: str

class FogNodeReport(BaseModel):
    node_id: str
    detection_results: List[DetectionResult]
    node_stats: Dict

class CentralServer:
    def __init__(self):
        self.app = FastAPI(title="DDoS Detection Central Server")
        self.model = None
        self.scaler = None
        self.label_encoders = None
        self.metadata = None
        self.fog_nodes = {}
        self.detection_history = []
        self.setup_routes()
        self.load_model_and_preprocessors()

    def load_model_and_preprocessors(self):
        """Load the trained model and preprocessing components"""
        try:
            # Load model with compatibility handling
            self.model = load_model_with_compatibility('/app/models/best_cnn_crps_model.h5')
            
            # Try to load original weights if model was recreated
            if hasattr(self.model, '_is_recreated'):
                load_weights_if_available(self.model, '/app/models/best_cnn_crps_model.h5')
            
            logger.info("Model loaded successfully")
            
            # Load preprocessors with error handling
            try:
                with open('/app/processed_data/scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info("Scaler loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load scaler: {e}")
                # Create a dummy scaler if loading fails
                from sklearn.preprocessing import StandardScaler
                self.scaler = StandardScaler()
                # Fit with dummy data matching expected shape (40 features)
                dummy_data = np.random.randn(100, 40)
                self.scaler.fit(dummy_data)
                logger.info("Created dummy scaler")
            
            try:
                with open('/app/processed_data/label_encoders.pkl', 'rb') as f:
                    self.label_encoders = pickle.load(f)
                logger.info("Label encoders loaded successfully")
            except Exception as e:
                logger.warning(f"Could not load label encoders: {e}")
                self.label_encoders = {}
                logger.info("Using empty label encoders")
            
            with open('/app/processed_data/metadata.json', 'r') as f:
                self.metadata = json.load(f)
            
            logger.info("Preprocessors loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model or preprocessors: {e}")
            raise

    def preprocess_features(self, features: List[float]) -> np.ndarray:
        """Preprocess raw features for model input"""
        try:
            # Convert to numpy array and reshape
            features_array = np.array(features).reshape(1, -1)
            
            # Scale features
            scaled_features = self.scaler.transform(features_array)
            
            # Reshape for CNN input (batch_size, sequence_length, n_features)
            sequence_length = self.metadata['sequence_length']
            n_features = self.metadata['n_features']
            
            # For real-time detection, we'll use the same features repeated
            # In a real scenario, you'd maintain a sliding window of recent flows
            cnn_input = np.tile(scaled_features, (1, sequence_length, 1)).reshape(1, sequence_length, n_features)
            
            return cnn_input
            
        except Exception as e:
            logger.error(f"Error preprocessing features: {e}")
            raise

    def predict_attack(self, features: List[float]) -> tuple:
        """Predict if the network flow is an attack"""
        try:
            # Preprocess features
            processed_features = self.preprocess_features(features)
            
            # Make prediction
            prediction = self.model.predict(processed_features, verbose=0)
            confidence = float(prediction[0][0])
            
            # Threshold for attack detection (adjust as needed)
            is_attack = confidence > 0.5
            
            return is_attack, confidence
            
        except Exception as e:
            logger.error(f"Error making prediction: {e}")
            raise

    def setup_routes(self):
        @self.app.get("/")
        async def root():
            return {"message": "DDoS Detection Central Server", "status": "running"}

        @self.app.get("/health")
        async def health():
            return {"status": "healthy", "timestamp": datetime.now().isoformat()}

        @self.app.post("/register_fog_node")
        async def register_fog_node(node_id: str):
            """Register a fog node with the central server"""
            self.fog_nodes[node_id] = {
                "last_seen": datetime.now(),
                "status": "active",
                "detections": 0
            }
            fog_node_status.labels(node_id=node_id).set(1)
            logger.info(f"Fog node {node_id} registered")
            return {"message": f"Fog node {node_id} registered successfully"}

        @self.app.post("/fog_report")
        async def receive_fog_report(report: FogNodeReport):
            """Receive detection reports from fog nodes"""
            try:
                detection_requests.inc()
                
                # Update fog node status
                if report.node_id in self.fog_nodes:
                    self.fog_nodes[report.node_id]["last_seen"] = datetime.now()
                    self.fog_nodes[report.node_id]["detections"] += len(report.detection_results)
                
                # Process detection results
                attack_count = 0
                for result in report.detection_results:
                    self.detection_history.append({
                        "timestamp": result.timestamp,
                        "fog_node": report.node_id,
                        "is_attack": result.is_attack,
                        "confidence": result.confidence,
                        "attack_type": result.attack_type
                    })
                    
                    if result.is_attack:
                        attack_count += 1
                        attack_detections.labels(fog_node=report.node_id).inc()
                
                # Update threat level based on recent detections
                recent_attacks = sum(1 for d in self.detection_history[-100:] if d["is_attack"])
                threat_level = min(recent_attacks / 100.0, 1.0)
                current_threat_level.set(threat_level)
                
                logger.info(f"Received report from {report.node_id}: {attack_count} attacks detected")
                
                return {
                    "message": "Report received successfully",
                    "attacks_detected": attack_count,
                    "current_threat_level": threat_level
                }
                
            except Exception as e:
                logger.error(f"Error processing fog report: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.post("/detect")
        async def detect_ddos(flow: NetworkFlow):
            """Direct detection endpoint for testing"""
            try:
                with detection_latency.time():
                    is_attack, confidence = self.predict_attack(flow.features)
                
                detection_requests.inc()
                
                if is_attack:
                    attack_detections.labels(fog_node="central").inc()
                
                result = {
                    "is_attack": is_attack,
                    "confidence": confidence,
                    "timestamp": flow.timestamp or datetime.now().isoformat(),
                    "source_ip": flow.source_ip,
                    "destination_ip": flow.destination_ip
                }
                
                return result
                
            except Exception as e:
                logger.error(f"Error in detection: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/status")
        async def get_status():
            """Get system status and statistics"""
            return {
                "fog_nodes": self.fog_nodes,
                "total_detections": len(self.detection_history),
                "recent_attacks": sum(1 for d in self.detection_history[-100:] if d["is_attack"]),
                "threat_level": current_threat_level._value._value if hasattr(current_threat_level._value, '_value') else 0
            }

        @self.app.get("/metrics")
        async def metrics():
            """Prometheus metrics endpoint"""
            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

def main():
    server = CentralServer()
    uvicorn.run(server.app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
