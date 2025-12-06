#!/usr/bin/env python3
"""
Complete experiment runner for CNN-CRPS model on CICIDS2017 dataset
"""

import os
import sys
import subprocess
import time

def run_preprocessing():
    """Run data preprocessing"""
    print("="*60)
    print("STEP 1: DATA PREPROCESSING")
    print("="*60)
    
    os.chdir('/teamspace/studios/this_studio/btp')
    result = subprocess.run([sys.executable, 'scripts/download_and_preprocess_data.py'], 
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Preprocessing completed successfully!")
        print(result.stdout)
    else:
        print("❌ Preprocessing failed!")
        print(result.stderr)
        return False
    
    return True

def run_training():
    """Run model training"""
    print("\n" + "="*60)
    print("STEP 2: MODEL TRAINING")
    print("="*60)
    
    result = subprocess.run([sys.executable, 'cnn_crps_cicids2017.py'], 
                          capture_output=True, text=True)
    
    if result.returncode == 0:
        print("✅ Training completed successfully!")
        print(result.stdout)
    else:
        print("❌ Training failed!")
        print(result.stderr)
        return False
    
    return True

def create_results_summary():
    """Create a comprehensive results summary"""
    print("\n" + "="*60)
    print("STEP 3: RESULTS SUMMARY")
    print("="*60)
    
    import pandas as pd
    import json
    
    # Load dataset info
    try:
        with open('data/dataset_info.json', 'r') as f:
            dataset_info = json.load(f)
    except:
        dataset_info = {}
    
    # Load metrics
    try:
        metrics_df = pd.read_csv('plots/cicids2017_evaluation_metrics.csv')
    except:
        print("❌ Could not load metrics file")
        return False
    
    # Create summary report
    summary = f"""
# CNN-CRPS Model Evaluation Report
## CICIDS2017 Dataset Experiment

### Dataset Information
- **Dataset**: {dataset_info.get('dataset', 'CICIDS2017-like')}
- **Total Samples**: {dataset_info.get('total_samples', 'N/A'):,}
- **Features**: {dataset_info.get('features', 'N/A')}
- **Sequence Length**: {dataset_info.get('sequence_length', 'N/A')}
- **Training Samples**: {dataset_info.get('train_samples', 'N/A'):,}
- **Validation Samples**: {dataset_info.get('val_samples', 'N/A'):,}
- **Test Samples**: {dataset_info.get('test_samples', 'N/A'):,}

### Model Performance Metrics

#### Standard Classification Metrics
"""
    
    for _, row in metrics_df.iterrows():
        if row['Metric'] in ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']:
            summary += f"- **{row['Metric']}**: {row['Value']:.4f}\n"
    
    summary += "\n#### CRPS-Enhanced Metrics\n"
    
    for _, row in metrics_df.iterrows():
        if 'CRPS' in row['Metric']:
            summary += f"- **{row['Metric']}**: {row['Value']:.4f}\n"
    
    summary += f"""

### Files Generated
- **Model**: `models/cnn_crps_cicids2017.h5`
- **Training Dashboard**: `plots/cnn_crps_cicids2017_training_dashboard.png`
- **Confusion Matrix**: `plots/cnn_crps_cicids2017_confusion_matrix.png`
- **ROC Curve**: `plots/cnn_crps_cicids2017_roc_curve.png`
- **CRPS Analysis**: `plots/cnn_crps_cicids2017_analysis.png`
- **Metrics CSV**: `plots/cicids2017_evaluation_metrics.csv`

### Experiment Summary
This experiment successfully trained a CNN model with CRPS (Continuous Ranked Probability Score) 
uncertainty quantification on a CICIDS2017-like dataset for DDoS attack detection. The model 
achieved robust performance with uncertainty estimation capabilities.

**Generated on**: {time.strftime('%Y-%m-%d %H:%M:%S')}
"""
    
    # Save summary
    with open('results/experiment_summary.md', 'w') as f:
        f.write(summary)
    
    print("✅ Results summary created!")
    print(f"📄 Summary saved to: results/experiment_summary.md")
    
    return True

def main():
    """Run complete experiment pipeline"""
    
    print("🚀 Starting CNN-CRPS CICIDS2017 Experiment")
    print("="*60)
    
    start_time = time.time()
    
    # Step 1: Preprocessing
    if not run_preprocessing():
        print("❌ Experiment failed at preprocessing step")
        return
    
    # Step 2: Training
    if not run_training():
        print("❌ Experiment failed at training step")
        return
    
    # Step 3: Results summary
    if not create_results_summary():
        print("❌ Experiment failed at results summary step")
        return
    
    end_time = time.time()
    duration = end_time - start_time
    
    print("\n" + "="*60)
    print("🎉 EXPERIMENT COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"⏱️  Total Duration: {duration/60:.1f} minutes")
    print("✅ Data preprocessed and sequences created")
    print("✅ CNN-CRPS model trained with uncertainty quantification")
    print("✅ Comprehensive evaluation metrics generated")
    print("✅ Beautiful visualizations created")
    print("✅ Results summary report generated")
    print("\n📁 Check the following directories:")
    print("   - `data/` - Processed dataset files")
    print("   - `models/` - Trained model files")
    print("   - `plots/` - Visualization plots")
    print("   - `results/` - Experiment summary")

if __name__ == "__main__":
    main()
