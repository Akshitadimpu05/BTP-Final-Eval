#!/usr/bin/env python3
"""
Data download and preprocessing for CICIDS2017 dataset
Focuses on DDoS attack detection with sequence generation for CNN-CRPS model
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import requests
from tqdm import tqdm
import zipfile
import warnings
warnings.filterwarnings('ignore')

class CICIDS2017Preprocessor:
    """Preprocessor for CICIDS2017 dataset"""
    
    def __init__(self, data_dir="data", output_dir="data"):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Create directories
        os.makedirs(data_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)
    
    def download_sample_data(self):
        """Create a synthetic CICIDS2017-like dataset for demonstration"""
        print("Creating synthetic CICIDS2017-like dataset...")
        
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
        
        # Generate synthetic data
        np.random.seed(42)
        n_samples = 50000
        
        # Normal traffic patterns
        normal_samples = n_samples // 2
        normal_data = np.random.normal(0, 1, (normal_samples, len(feature_names)))
        
        # DDoS attack patterns (higher values for certain features)
        ddos_samples = n_samples - normal_samples
        ddos_data = np.random.normal(0, 1, (ddos_samples, len(feature_names)))
        
        # Make DDoS traffic more distinctive
        ddos_data[:, :10] *= 3  # Higher flow characteristics
        ddos_data[:, 10:20] += 2  # Different packet patterns
        ddos_data[:, 20:30] *= 0.5  # Lower IAT values
        
        # Combine data
        X = np.vstack([normal_data, ddos_data])
        y = np.hstack([np.zeros(normal_samples), np.ones(ddos_samples)])
        
        # Create DataFrame
        df = pd.DataFrame(X, columns=feature_names)
        df['Label'] = ['BENIGN' if label == 0 else 'DDoS' for label in y]
        
        # Save to CSV
        csv_path = os.path.join(self.data_dir, 'cicids2017_sample.csv')
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Synthetic dataset created: {csv_path}")
        print(f"   Total samples: {len(df):,}")
        print(f"   Normal traffic: {sum(df['Label'] == 'BENIGN'):,}")
        print(f"   DDoS attacks: {sum(df['Label'] == 'DDoS'):,}")
        
        return csv_path
    
    def load_and_clean_data(self, csv_path):
        """Load and clean the dataset"""
        print("Loading and cleaning dataset...")
        
        # Load data
        df = pd.read_csv(csv_path)
        print(f"Original dataset shape: {df.shape}")
        
        # Handle missing values
        df = df.dropna()
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Convert labels to binary (DDoS vs Normal)
        df['Binary_Label'] = (df['Label'] != 'BENIGN').astype(int)
        
        print(f"Cleaned dataset shape: {df.shape}")
        print(f"Class distribution:")
        print(df['Binary_Label'].value_counts())
        
        return df
    
    def create_sequences(self, X, y, sequence_length=10, step_size=1):
        """Create sequences for CNN input"""
        print(f"Creating sequences with length {sequence_length}...")
        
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
        
        return sequences, labels
    
    def preprocess_data(self, csv_path=None):
        """Complete preprocessing pipeline"""
        
        if csv_path is None:
            csv_path = self.download_sample_data()
        
        # Load and clean data
        df = self.load_and_clean_data(csv_path)
        
        # Separate features and labels
        feature_columns = [col for col in df.columns if col not in ['Label', 'Binary_Label']]
        X = df[feature_columns].values
        y = df['Binary_Label'].values
        
        # Scale features
        print("Scaling features...")
        X_scaled = self.scaler.fit_transform(X)
        
        # Create sequences
        X_sequences, y_sequences = self.create_sequences(X_scaled, y, sequence_length=10)
        
        # Split data
        print("Splitting data...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X_sequences, y_sequences, test_size=0.4, random_state=42, stratify=y_sequences
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )
        
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")
        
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
            'dataset': 'CICIDS2017-like',
            'total_samples': len(df),
            'features': len(feature_columns),
            'sequence_length': 10,
            'train_samples': len(X_train),
            'val_samples': len(X_val),
            'test_samples': len(X_test),
            'normal_ratio': (y_sequences == 0).mean(),
            'attack_ratio': (y_sequences == 1).mean()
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
    print("CICIDS2017 DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = CICIDS2017Preprocessor()
    
    # Preprocess data
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess_data()
    
    print("\n" + "="*60)
    print("🎉 DATA PREPROCESSING COMPLETED!")
    print("="*60)
    print("✅ CICIDS2017-like dataset downloaded and processed")
    print("✅ Sequences created for CNN input")
    print("✅ Data split into train/validation/test sets")
    print("✅ All files saved to data directory")

if __name__ == "__main__":
    main()
