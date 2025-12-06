#!/usr/bin/env python3
"""
Create a balanced and realistic CICIDS2017 dataset for DDoS detection
Adds noise and variations to prevent overfitting
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class BalancedCICIDS2017Generator:
    """Generator for balanced CICIDS2017-like dataset with realistic variations"""
    
    def __init__(self, data_dir="data", output_dir="data"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.scaler = StandardScaler()
        
        # Create directories
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
    
    def create_balanced_dataset(self):
        """Create a more balanced and realistic dataset"""
        print("Creating balanced CICIDS2017 dataset with realistic variations...")
        
        # Feature names from CICIDS2017
        feature_names = [
            'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
            'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
            'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean',
            'Fwd Packet Length Std', 'Bwd Packet Length Max', 'Bwd Packet Length Min',
            'Bwd Packet Length Mean', 'Bwd Packet Length Std', 'Flow Bytes/s',
            'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Std', 'Flow IAT Max',
            'Flow IAT Min', 'Fwd IAT Total', 'Fwd IAT Mean', 'Fwd IAT Std',
            'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total', 'Bwd IAT Mean',
            'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags',
            'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length',
            'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length',
            'Max Packet Length', 'Packet Length Mean', 'Packet Length Std',
            'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count',
            'RST Flag Count', 'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count',
            'CWE Flag Count', 'ECE Flag Count', 'Down/Up Ratio', 'Average Packet Size',
            'Avg Fwd Segment Size', 'Avg Bwd Segment Size', 'Fwd Header Length.1',
            'Fwd Avg Bytes/Bulk', 'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate',
            'Bwd Avg Bytes/Bulk', 'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate',
            'Subflow Fwd Packets', 'Subflow Fwd Bytes', 'Subflow Bwd Packets',
            'Subflow Bwd Bytes', 'Init_Win_bytes_forward', 'Init_Win_bytes_backward',
            'act_data_pkt_fwd', 'min_seg_size_forward', 'Active Mean', 'Active Std',
            'Active Max', 'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min'
        ]
        
        # Set random seed for reproducibility
        np.random.seed(42)
        
        # Create multiple classes of traffic with realistic variations
        total_samples = 80000  # Increased dataset size
        
        # 1. Normal HTTP traffic (40%)
        normal_http = int(total_samples * 0.4)
        http_data = self._generate_traffic_pattern(normal_http, len(feature_names), 'normal_http')
        
        # 2. Normal HTTPS traffic (20%)
        normal_https = int(total_samples * 0.2)
        https_data = self._generate_traffic_pattern(normal_https, len(feature_names), 'normal_https')
        
        # 3. DDoS UDP Flood (15%)
        ddos_udp = int(total_samples * 0.15)
        udp_flood_data = self._generate_traffic_pattern(ddos_udp, len(feature_names), 'ddos_udp')
        
        # 4. DDoS TCP SYN Flood (15%)
        ddos_syn = int(total_samples * 0.15)
        syn_flood_data = self._generate_traffic_pattern(ddos_syn, len(feature_names), 'ddos_syn')
        
        # 5. DDoS HTTP Flood (10%)
        ddos_http = total_samples - (normal_http + normal_https + ddos_udp + ddos_syn)
        http_flood_data = self._generate_traffic_pattern(ddos_http, len(feature_names), 'ddos_http')
        
        # Combine all data
        all_data = np.vstack([http_data, https_data, udp_flood_data, syn_flood_data, http_flood_data])
        
        # Create labels (0 for normal, 1 for attack)
        labels = np.hstack([
            np.zeros(normal_http + normal_https),  # Normal traffic
            np.ones(ddos_udp + ddos_syn + ddos_http)  # Attack traffic
        ])
        
        # Add realistic noise to prevent overfitting
        noise_factor = 0.1
        noise = np.random.normal(0, noise_factor, all_data.shape)
        all_data += noise
        
        # Create DataFrame
        df = pd.DataFrame(all_data, columns=feature_names)
        df['Label'] = ['BENIGN' if label == 0 else 'DDoS' for label in labels]
        df['Binary_Label'] = labels
        
        # Add some edge cases and borderline samples
        df = self._add_edge_cases(df, feature_names)
        
        # Save to CSV
        csv_path = os.path.join(self.data_dir, 'balanced_cicids2017.csv')
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Balanced dataset created: {csv_path}")
        print(f"   Total samples: {len(df):,}")
        print(f"   Normal traffic: {sum(df['Binary_Label'] == 0):,} ({sum(df['Binary_Label'] == 0)/len(df)*100:.1f}%)")
        print(f"   DDoS attacks: {sum(df['Binary_Label'] == 1):,} ({sum(df['Binary_Label'] == 1)/len(df)*100:.1f}%)")
        
        return csv_path
    
    def _generate_traffic_pattern(self, n_samples, n_features, traffic_type):
        """Generate specific traffic patterns"""
        
        if traffic_type == 'normal_http':
            # Normal HTTP traffic characteristics
            data = np.random.normal(0, 1, (n_samples, n_features))
            # Moderate flow duration and packet sizes
            data[:, 0] *= 0.5  # Flow duration
            data[:, 1:5] = np.abs(data[:, 1:5]) * 0.8  # Packet counts and lengths
            
        elif traffic_type == 'normal_https':
            # Normal HTTPS traffic (encrypted, different patterns)
            data = np.random.normal(0.2, 0.8, (n_samples, n_features))
            data[:, 5:10] = np.abs(data[:, 5:10]) * 0.6  # Different packet length patterns
            
        elif traffic_type == 'ddos_udp':
            # UDP flood characteristics
            data = np.random.normal(1.5, 1.2, (n_samples, n_features))
            data[:, 1] = np.abs(data[:, 1]) * 3 + 100  # High forward packet count
            data[:, 14] = np.abs(data[:, 14]) * 5  # High flow packets/s
            data[:, 30:35] = 0  # No PSH/URG flags typically
            
        elif traffic_type == 'ddos_syn':
            # SYN flood characteristics
            data = np.random.normal(1.0, 1.5, (n_samples, n_features))
            data[:, 44] = np.abs(data[:, 44]) * 10 + 50  # High SYN flag count
            data[:, 2] = np.abs(data[:, 2]) * 0.1  # Low backward packets
            data[:, 0] = np.abs(data[:, 0]) * 0.3  # Short flow duration
            
        elif traffic_type == 'ddos_http':
            # HTTP flood characteristics
            data = np.random.normal(0.8, 1.3, (n_samples, n_features))
            data[:, 1:3] = np.abs(data[:, 1:3]) * 2  # Moderate packet counts
            data[:, 14] = np.abs(data[:, 14]) * 4  # High flow rate
            data[:, 46] = np.abs(data[:, 46]) * 3  # High ACK count
            
        return data
    
    def _add_edge_cases(self, df, feature_names):
        """Add edge cases and borderline samples to make classification more challenging"""
        
        print("Adding edge cases and borderline samples...")
        
        # Add samples that are between normal and attack
        n_edge_cases = int(len(df) * 0.05)  # 5% edge cases
        
        edge_cases = []
        edge_labels = []
        
        for i in range(n_edge_cases):
            # Create samples that mix normal and attack characteristics
            if np.random.random() > 0.5:
                # Normal traffic with some attack-like features
                base_sample = df[df['Binary_Label'] == 0].sample(1).iloc[0][feature_names].values
                attack_sample = df[df['Binary_Label'] == 1].sample(1).iloc[0][feature_names].values
                
                # Mix 70% normal, 30% attack characteristics
                mixed_sample = 0.7 * base_sample + 0.3 * attack_sample
                edge_cases.append(mixed_sample)
                edge_labels.append(0)  # Still labeled as normal
            else:
                # Attack traffic with some normal-like features
                base_sample = df[df['Binary_Label'] == 1].sample(1).iloc[0][feature_names].values
                normal_sample = df[df['Binary_Label'] == 0].sample(1).iloc[0][feature_names].values
                
                # Mix 70% attack, 30% normal characteristics
                mixed_sample = 0.7 * base_sample + 0.3 * normal_sample
                edge_cases.append(mixed_sample)
                edge_labels.append(1)  # Still labeled as attack
        
        # Create DataFrame for edge cases
        edge_df = pd.DataFrame(edge_cases, columns=feature_names)
        edge_df['Binary_Label'] = edge_labels
        edge_df['Label'] = ['BENIGN' if label == 0 else 'DDoS' for label in edge_labels]
        
        # Combine with original data
        df_combined = pd.concat([df, edge_df], ignore_index=True)
        
        print(f"   Added {n_edge_cases:,} edge cases")
        
        return df_combined
    
    def load_and_clean_data(self, csv_path):
        """Load and clean the dataset"""
        print("Loading and cleaning balanced dataset...")
        
        # Load data
        df = pd.read_csv(csv_path)
        print(f"Original dataset shape: {df.shape}")
        
        # Handle missing values
        df = df.dropna()
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        print(f"Cleaned dataset shape: {df.shape}")
        print(f"Class distribution:")
        print(df['Binary_Label'].value_counts())
        print(f"Class balance: {df['Binary_Label'].value_counts(normalize=True)}")
        
        return df
    
    def create_sequences(self, X, y, sequence_length=10, step_size=2):
        """Create sequences with more overlap to increase data diversity"""
        print(f"Creating sequences with length {sequence_length} and step size {step_size}...")
        
        sequences = []
        labels = []
        
        for i in range(0, len(X) - sequence_length + 1, step_size):
            sequence = X[i:i + sequence_length]
            label = y[i + sequence_length - 1]  # Use the last label in the sequence
            
            sequences.append(sequence)
            labels.append(label)
        
        sequences = np.array(sequences)
        labels = np.array(labels)
        
        print(f"Created {len(sequences):,} sequences")
        print(f"Sequence shape: {sequences.shape}")
        print(f"Label distribution in sequences:")
        unique, counts = np.unique(labels, return_counts=True)
        for u, c in zip(unique, counts):
            print(f"  Class {u}: {c:,} ({c/len(labels)*100:.1f}%)")
        
        return sequences, labels
    
    def preprocess_data(self, csv_path=None):
        """Complete preprocessing pipeline"""
        
        if csv_path is None:
            csv_path = self.create_balanced_dataset()
        
        # Load and clean data
        df = self.load_and_clean_data(csv_path)
        
        # Separate features and labels
        feature_columns = [col for col in df.columns if col not in ['Label', 'Binary_Label']]
        X = df[feature_columns].values
        y = df['Binary_Label'].values
        
        # Scale features
        print("Scaling features...")
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences with smaller step size for more diversity
        X_sequences, y_sequences = self.create_sequences(X_scaled, y, sequence_length=10, step_size=2)
        
        # Split data with stratification
        print("Splitting data with stratification...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_sequences, y_sequences, test_size=0.4, random_state=42, stratify=y_sequences
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"  Class distribution: {np.bincount(y_train.astype(int))}")
        print(f"Validation set: {X_val.shape}")
        print(f"  Class distribution: {np.bincount(y_val.astype(int))}")
        print(f"Test set: {X_test.shape}")
        print(f"  Class distribution: {np.bincount(y_test.astype(int))}")
        
        # Save processed data
        output_files = {
            'X_train.npy': X_train,
            'X_val.npy': X_val,
            'X_test.npy': X_test,
            'y_train.npy': y_train,
            'y_val.npy': y_val,
            'y_test.npy': y_test
        }
        
        for filename, data in output_files.items():
            filepath = os.path.join(self.output_dir, filename)
            np.save(filepath, data)
            print(f"✅ Saved: {filepath}")
        
        # Save scaler
        import joblib
        scaler_path = os.path.join(self.output_dir, 'scaler.pkl')
        joblib.dump(self.scaler, scaler_path)
        print(f"✅ Saved scaler: {scaler_path}")
        
        # Save dataset info
        info = {
            'dataset': 'Balanced CICIDS2017-like',
            'total_samples': len(df),
            'features': len(feature_columns),
            'sequence_length': 10,
            'step_size': 2,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'normal_ratio': (y_sequences == 0).mean(),
            'attack_ratio': (y_sequences == 1).mean(),
            'class_balance': 'Improved balance with edge cases'
        }
        
        import json
        info_path = os.path.join(self.output_dir, 'dataset_info.json')
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"✅ Saved dataset info: {info_path}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test

def main():
    """Main preprocessing function"""
    
    print("="*60)
    print("BALANCED CICIDS2017 DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = BalancedCICIDS2017Generator()
    
    # Preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data()
    
    print("\n" + "="*60)
    print("🎉 BALANCED DATA PREPROCESSING COMPLETED!")
    print("="*60)
    print("✅ Balanced CICIDS2017 dataset created with realistic variations")
    print("✅ Edge cases added to prevent overfitting")
    print("✅ Sequences created with overlapping windows")
    print("✅ Data properly stratified and split")
    print("✅ All files saved to data directory")

if __name__ == "__main__":
    main()
