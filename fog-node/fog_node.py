import asyncio
import json
import logging
import os
import pickle
from datetime import datetime
from typing import Any

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)
import random
import time
from datetime import datetime
from typing import Dict, List, Optional

import httpx
import numpy as np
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

# Get environment variables
NODE_ID = os.getenv('NODE_ID', 'fog-node-1')
CENTRAL_SERVER_URL = os.getenv('CENTRAL_SERVER_URL', 'http://central-server:8000')
PORT = int(os.getenv('PORT', '8001'))

# Prometheus metrics
processed_flows = Counter('fog_node_processed_flows_total', 'Total processed network flows', ['node_id'])
detection_latency = Histogram('fog_node_detection_latency_seconds', 'Detection latency', ['node_id'])
local_attacks_detected = Counter('fog_node_attacks_detected_total', 'Local attacks detected', ['node_id'])
node_health = Gauge('fog_node_health', 'Node health status', ['node_id'])

class NetworkFlow(BaseModel):
    features: List[float]
    timestamp: Optional[str] = None
    source_ip: Optional[str] = None
    destination_ip: Optional[str] = None

class DetectionResult(BaseModel):
    is_attack: bool
    confidence: float
    attack_type: Optional[str] = None
    timestamp: datetime
    fog_node_id: str
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class FogNodeReport(BaseModel):
    node_id: str
    detection_results: List[DetectionResult]
    node_stats: Dict
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }

class FogNode:
    def __init__(self, node_id: str):
        self.node_id = node_id
        self.app = FastAPI(title=f"Fog Node {node_id}")
        self.model = None
        self.scaler = None
        self.label_encoders = None
        self.metadata = None
        self.detection_buffer = []
        self.stats = {
            "processed_flows": 0,
            "detected_attacks": 0,
            "start_time": datetime.now(),
            "last_report": None
        }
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
            
            logger.info(f"Model loaded successfully for {self.node_id}")
            
            # Load preprocessors with error handling
            try:
                with open('/app/processed_data/scaler.pkl', 'rb') as f:
                    self.scaler = pickle.load(f)
                logger.info(f"Scaler loaded successfully for {self.node_id}")
            except Exception as e:
                logger.warning(f"Could not load scaler for {self.node_id}: {e}")
                # Create a dummy scaler if loading fails
                from sklearn.preprocessing import StandardScaler
                self.scaler = StandardScaler()
                # Fit with dummy data matching expected shape (40 features)
                dummy_data = np.random.randn(100, 40)
                self.scaler.fit(dummy_data)
                logger.info(f"Created dummy scaler for {self.node_id}")
            
            try:
                with open('/app/processed_data/label_encoders.pkl', 'rb') as f:
                    self.label_encoders = pickle.load(f)
                logger.info(f"Label encoders loaded successfully for {self.node_id}")
            except Exception as e:
                logger.warning(f"Could not load label encoders for {self.node_id}: {e}")
                self.label_encoders = {}
                logger.info(f"Using empty label encoders for {self.node_id}")
            
            with open('/app/processed_data/metadata.json', 'r') as f:
                self.metadata = json.load(f)
            
            logger.info(f"Preprocessors loaded successfully for {self.node_id}")
            node_health.labels(node_id=self.node_id).set(1)
            
        except Exception as e:
            logger.error(f"Error loading model or preprocessors for {self.node_id}: {e}")
            node_health.labels(node_id=self.node_id).set(0)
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
            logger.error(f"Error preprocessing features in {self.node_id}: {e}")
            raise

    def predict_attack(self, features: List[float]) -> tuple:
        """Predict if the network flow is an attack"""
        try:
            with detection_latency.labels(node_id=self.node_id).time():
                # Preprocess features
                processed_features = self.preprocess_features(features)
                
                # Make prediction
                prediction = self.model.predict(processed_features, verbose=0)
                confidence = float(prediction[0][0])
                
                # Threshold for attack detection (adjust as needed)
                is_attack = confidence > 0.5
                
                return is_attack, confidence
            
        except Exception as e:
            logger.error(f"Error making prediction in {self.node_id}: {e}")
            raise

    async def register_with_central_server(self):
        """Register this fog node with the central server"""
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{CENTRAL_SERVER_URL}/register_fog_node",
                    params={"node_id": self.node_id}
                )
                if response.status_code == 200:
                    logger.info(f"Successfully registered {self.node_id} with central server")
                else:
                    logger.error(f"Failed to register {self.node_id}: {response.text}")
        except Exception as e:
            logger.error(f"Error registering {self.node_id} with central server: {e}")

    async def send_report_to_central_server(self):
        """Send detection results to central server"""
        if not self.detection_buffer:
            return
        
        try:
            # Create a copy of the detection results with serializable timestamps
            serializable_results = []
            for result in self.detection_buffer:
                result_dict = result.dict()
                if isinstance(result_dict.get('timestamp'), datetime):
                    result_dict['timestamp'] = result_dict['timestamp'].isoformat()
                serializable_results.append(result_dict)
            
            # Create a copy of stats with serializable timestamps
            stats = self.stats.copy()
            for key, value in stats.items():
                if isinstance(value, datetime):
                    stats[key] = value.isoformat()
            
            report = {
                'node_id': self.node_id,
                'detection_results': serializable_results,
                'node_stats': stats
            }
            
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    f"{CENTRAL_SERVER_URL}/fog_report",
                    json=report,
                    timeout=10.0
                )
                
                if response.status_code == 200:
                    logger.info(f"Successfully sent report from {self.node_id}")
                    self.detection_buffer.clear()
                    self.stats["last_report"] = datetime.now()
                else:
                    logger.error(f"Failed to send report from {self.node_id}: {response.text}")
        except Exception as e:
            logger.error(f"Error sending report from {self.node_id}: {str(e)}", exc_info=True)

    async def periodic_reporting(self):
        """Periodically send reports to central server"""
        while True:
            await asyncio.sleep(30)  # Report every 30 seconds
            await self.send_report_to_central_server()

    def setup_routes(self):
        @self.app.get("/")
        async def root():
            return {
                "message": f"Fog Node {self.node_id}",
                "status": "running",
                "stats": self.stats
            }

        @self.app.get("/health")
        async def health():
            return {
                "node_id": self.node_id,
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "stats": self.stats
            }

        @self.app.post("/process_flow")
        async def process_network_flow(flow: NetworkFlow):
            """Process a network flow and detect if it's an attack"""
            try:
                processed_flows.labels(node_id=self.node_id).inc()
                self.stats["processed_flows"] += 1
                
                # Detect attack
                is_attack, confidence = self.predict_attack(flow.features)
                
                if is_attack:
                    local_attacks_detected.labels(node_id=self.node_id).inc()
                    self.stats["detected_attacks"] += 1
                
                # Create detection result with properly formatted timestamp
                result = DetectionResult(
                    is_attack=is_attack,
                    confidence=confidence,
                    attack_type="DDoS" if is_attack else None,
                    timestamp=datetime.now(),
                    fog_node_id=self.node_id
                )
                
                # Add to buffer for reporting
                self.detection_buffer.append(result)
                
                # If buffer is full or attack detected, send immediately
                if len(self.detection_buffer) >= 10 or is_attack:
                    await self.send_report_to_central_server()
                
                return result.dict()
                
            except Exception as e:
                logger.error(f"Error processing flow in {self.node_id}: {e}")
                raise HTTPException(status_code=500, detail=str(e))

        @self.app.get("/stats")
        async def get_stats():
            """Get node statistics"""
            return {
                "node_id": self.node_id,
                "stats": self.stats,
                "buffer_size": len(self.detection_buffer)
            }

        @self.app.get("/metrics")
        async def metrics():
            """Prometheus metrics endpoint"""
            return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

async def main():
    fog_node = FogNode(NODE_ID)
    
    # Register with central server
    await fog_node.register_with_central_server()
    
    # Start periodic reporting task
    asyncio.create_task(fog_node.periodic_reporting())
    
    # Start the server
    config = uvicorn.Config(fog_node.app, host="0.0.0.0", port=PORT)
    server = uvicorn.Server(config)
    await server.serve()

if __name__ == "__main__":
    asyncio.run(main())
