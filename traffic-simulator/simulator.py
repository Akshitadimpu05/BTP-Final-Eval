import asyncio
import json
import logging
import random
import time
from datetime import datetime
from typing import List

import httpx
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NetworkTrafficSimulator:
    def __init__(self):
        self.fog_nodes = [
            "http://fog-node-1:8001",
            "http://fog-node-2:8002", 
            "http://fog-node-3:8003"
        ]
        self.feature_names = [
            "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
            "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
            "num_compromised", "root_shell", "su_attempted", "num_root", "num_file_creations",
            "num_shells", "num_access_files", "is_host_login", "is_guest_login", "count",
            "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
            "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
            "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
            "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
            "dst_host_srv_serror_rate", "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
        ]

    def generate_normal_flow(self) -> List[float]:
        """Generate a normal network flow"""
        features = []
        
        # Duration (0-60000)
        features.append(random.uniform(0, 1000))
        
        # Protocol type (encoded: tcp=2, udp=1, icmp=0)
        features.append(random.choice([0, 1, 2]))
        
        # Service (encoded 0-69)
        features.append(random.randint(0, 69))
        
        # Flag (encoded 0-10)
        features.append(random.randint(0, 10))
        
        # Src bytes (0-1379963888)
        features.append(random.uniform(0, 10000))
        
        # Dst bytes (0-1309937401)
        features.append(random.uniform(0, 10000))
        
        # Land (0 or 1)
        features.append(random.choice([0, 1]))
        
        # Wrong fragment (0-3)
        features.append(random.randint(0, 3))
        
        # Urgent (0-14)
        features.append(random.randint(0, 3))
        
        # Hot (0-101)
        features.append(random.randint(0, 10))
        
        # Num failed logins (0-5)
        features.append(random.randint(0, 2))
        
        # Logged in (0 or 1)
        features.append(random.choice([0, 1]))
        
        # Num compromised (0-7479)
        features.append(random.randint(0, 10))
        
        # Root shell (0 or 1)
        features.append(random.choice([0, 1]))
        
        # Su attempted (0-2)
        features.append(random.randint(0, 2))
        
        # Num root (0-7468)
        features.append(random.randint(0, 10))
        
        # Num file creations (0-100)
        features.append(random.randint(0, 10))
        
        # Num shells (0-5)
        features.append(random.randint(0, 2))
        
        # Num access files (0-9)
        features.append(random.randint(0, 3))
        
        # Is host login (0 or 1)
        features.append(random.choice([0, 1]))
        
        # Is guest login (0 or 1)
        features.append(random.choice([0, 1]))
        
        # Count (0-511)
        features.append(random.randint(1, 100))
        
        # Srv count (0-511)
        features.append(random.randint(1, 100))
        
        # Serror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Srv serror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Rerror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Srv rerror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Same srv rate (0.0-1.0)
        features.append(random.uniform(0.5, 1.0))
        
        # Diff srv rate (0.0-1.0)
        features.append(random.uniform(0, 0.5))
        
        # Srv diff host rate (0.0-1.0)
        features.append(random.uniform(0, 0.3))
        
        # Dst host count (0-255)
        features.append(random.randint(1, 255))
        
        # Dst host srv count (0-255)
        features.append(random.randint(1, 255))
        
        # Dst host same srv rate (0.0-1.0)
        features.append(random.uniform(0.5, 1.0))
        
        # Dst host diff srv rate (0.0-1.0)
        features.append(random.uniform(0, 0.5))
        
        # Dst host same src port rate (0.0-1.0)
        features.append(random.uniform(0, 1.0))
        
        # Dst host srv diff host rate (0.0-1.0)
        features.append(random.uniform(0, 0.5))
        
        # Dst host serror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Dst host srv serror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Dst host rerror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        # Dst host srv rerror rate (0.0-1.0)
        features.append(random.uniform(0, 0.2))
        
        return features

    def generate_attack_flow(self) -> List[float]:
        """Generate a DDoS attack flow"""
        features = self.generate_normal_flow()
        
        # Modify features to simulate DDoS characteristics
        # High connection count
        features[21] = random.randint(200, 511)  # count
        features[22] = random.randint(200, 511)  # srv_count
        
        # High error rates
        features[23] = random.uniform(0.5, 1.0)  # serror_rate
        features[24] = random.uniform(0.5, 1.0)  # srv_serror_rate
        
        # Low same service rate (diverse services targeted)
        features[27] = random.uniform(0, 0.3)  # same_srv_rate
        features[28] = random.uniform(0.7, 1.0)  # diff_srv_rate
        
        # High destination host count
        features[30] = random.randint(200, 255)  # dst_host_count
        
        # High different host rate
        features[34] = random.uniform(0.7, 1.0)  # dst_host_srv_diff_host_rate
        
        return features

    def generate_ip_address(self) -> str:
        """Generate a random IP address"""
        return f"{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}.{random.randint(1, 254)}"

    async def send_flow_to_fog_node(self, fog_node_url: str, flow_data: dict):
        """Send a network flow to a fog node"""
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.post(f"{fog_node_url}/process_flow", json=flow_data)
                if response.status_code == 200:
                    result = response.json()
                    if result.get("is_attack"):
                        logger.info(f"Attack detected by {fog_node_url}: confidence={result.get('confidence', 0):.3f}")
                    return result
                else:
                    logger.error(f"Error from {fog_node_url}: {response.status_code}")
        except Exception as e:
            logger.error(f"Error sending flow to {fog_node_url}: {e}")
        return None

    async def simulate_traffic_burst(self, duration: int = 60, flows_per_second: int = 10, attack_probability: float = 0.1):
        """Simulate a burst of network traffic"""
        logger.info(f"Starting traffic simulation: {duration}s, {flows_per_second} flows/s, {attack_probability*100}% attack rate")
        
        start_time = time.time()
        total_flows = 0
        attack_flows = 0
        
        while time.time() - start_time < duration:
            batch_start = time.time()
            
            # Generate flows for this second
            tasks = []
            for _ in range(flows_per_second):
                # Decide if this is an attack flow
                is_attack = random.random() < attack_probability
                
                if is_attack:
                    features = self.generate_attack_flow()
                    attack_flows += 1
                else:
                    features = self.generate_normal_flow()
                
                # Create flow data
                flow_data = {
                    "features": features,
                    "timestamp": datetime.now().isoformat(),
                    "source_ip": self.generate_ip_address(),
                    "destination_ip": self.generate_ip_address()
                }
                
                # Select random fog node
                fog_node = random.choice(self.fog_nodes)
                
                # Add to tasks
                tasks.append(self.send_flow_to_fog_node(fog_node, flow_data))
                total_flows += 1
            
            # Execute all tasks for this second
            await asyncio.gather(*tasks, return_exceptions=True)
            
            # Wait for the rest of the second
            elapsed = time.time() - batch_start
            if elapsed < 1.0:
                await asyncio.sleep(1.0 - elapsed)
            
            # Log progress every 10 seconds
            if total_flows % (flows_per_second * 10) == 0:
                logger.info(f"Processed {total_flows} flows, {attack_flows} attacks ({attack_flows/total_flows*100:.1f}%)")
        
        logger.info(f"Simulation complete: {total_flows} total flows, {attack_flows} attack flows")

    async def run_continuous_simulation(self):
        """Run continuous traffic simulation with varying patterns"""
        logger.info("Starting continuous traffic simulation...")
        
        while True:
            # Normal traffic period (5 minutes)
            logger.info("Simulating normal traffic period...")
            await self.simulate_traffic_burst(duration=300, flows_per_second=5, attack_probability=0.02)
            
            # High traffic period (2 minutes)
            logger.info("Simulating high traffic period...")
            await self.simulate_traffic_burst(duration=120, flows_per_second=15, attack_probability=0.05)
            
            # Attack period (1 minute)
            logger.info("Simulating attack period...")
            await self.simulate_traffic_burst(duration=60, flows_per_second=20, attack_probability=0.3)
            
            # Cool down period (2 minutes)
            logger.info("Cool down period...")
            await asyncio.sleep(120)

async def main():
    simulator = NetworkTrafficSimulator()
    
    # Wait for fog nodes to be ready
    logger.info("Waiting for fog nodes to be ready...")
    await asyncio.sleep(30)
    
    # Start continuous simulation
    await simulator.run_continuous_simulation()

if __name__ == "__main__":
    asyncio.run(main())
