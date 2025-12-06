#!/usr/bin/env python3
"""
Improved CNN model with CRPS metrics for balanced DDoS detection
Reduced overfitting with better regularization and improved CRPS accuracy
"""

import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import confusion_matrix, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json

class ImprovedCNNCRPSModel:
    """Improved CNN model with better CRPS uncertainty quantification"""
    
    def __init__(self, input_shape=None, model_save_path="models", plots_save_path="plots"):
        self.input_shape = input_shape
        self.model_save_path = model_save_path
        self.plots_save_path = plots_save_path
        self.model = None
        self.history = None
        
        # Create directories
        os.makedirs(model_save_path, exist_ok=True)
        os.makedirs(plots_save_path, exist_ok=True)
    
    def quantile_loss(self, quantile):
        """Improved quantile loss for better CRPS calculation"""
        def loss(y_true, y_pred):
            y_true = tf.cast(y_true, tf.float32)
            y_pred = tf.cast(y_pred, tf.float32)
            error = y_true - y_pred
            return tf.reduce_mean(tf.maximum(quantile * error, (quantile - 1) * error))
        return loss
    
    def crps_loss_function(self, y_true, y_pred_quantiles):
        """Enhanced CRPS loss function"""
        y_true = tf.cast(y_true, tf.float32)
        q10, q50, q90 = y_pred_quantiles[:, 0], y_pred_quantiles[:, 1], y_pred_quantiles[:, 2]
        
        # Ensure quantile ordering: q10 <= q50 <= q90
        q10 = tf.minimum(q10, q50)
        q90 = tf.maximum(q50, q90)
        
        # CRPS calculation with proper weighting
        crps = (
            0.4 * (q90 - q10) +  # Interval width penalty
            0.1 * tf.maximum(q10 - y_true, 0.0) +  # Lower tail penalty
            0.1 * tf.maximum(y_true - q90, 0.0) +  # Upper tail penalty
            0.4 * tf.abs(q50 - y_true)  # Median accuracy
        )
        
        return tf.reduce_mean(crps)
    
    def build_model(self):
        """Build improved CNN model with better regularization"""
        
        print("Building improved CNN model with enhanced CRPS metrics...")
        
        inputs = keras.Input(shape=self.input_shape, name='input_layer')
        
        # Enhanced CNN layers with better regularization
        x = layers.Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(inputs)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        
        x = layers.Conv1D(filters=32, kernel_size=3, activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        
        # Global pooling with additional regularization
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.4)(x)
        
        # Reduced dense layers to prevent overfitting
        x = layers.Dense(64, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.5)(x)
        
        x = layers.Dense(32, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
        x = layers.Dropout(0.4)(x)
        
        # Multiple outputs for enhanced CRPS
        attack_prob = layers.Dense(1, activation='sigmoid', name='attack_prob')(x)
        
        # Separate branches for quantiles to improve CRPS accuracy
        quantile_branch = layers.Dense(16, activation='relu', kernel_regularizer=keras.regularizers.l2(0.01))(x)
        quantile_branch = layers.Dropout(0.3)(quantile_branch)
        
        q10_output = layers.Dense(1, activation='sigmoid', name='q10')(quantile_branch)
        q50_output = layers.Dense(1, activation='sigmoid', name='q50')(quantile_branch)
        q90_output = layers.Dense(1, activation='sigmoid', name='q90')(quantile_branch)
        
        self.model = keras.Model(inputs=inputs, outputs={
            'attack_prob': attack_prob,
            'q10': q10_output,
            'q50': q50_output,
            'q90': q90_output
        })
        
        # Enhanced compilation with better loss weighting for CRPS
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0005, beta_1=0.9, beta_2=0.999),
            loss={
                'attack_prob': 'binary_crossentropy',
                'q10': self.quantile_loss(0.1),
                'q50': self.quantile_loss(0.5),
                'q90': self.quantile_loss(0.9)
            },
            loss_weights={
                'attack_prob': 0.4,  # Reduced weight for classification
                'q10': 0.2,          # Increased weight for CRPS
                'q50': 0.2,
                'q90': 0.2
            },
            metrics={
                'attack_prob': ['accuracy', 'precision', 'recall'],
                'q10': ['mae'],
                'q50': ['mae'],
                'q90': ['mae']
            }
        )
        
        print("✅ Improved CNN-CRPS model built successfully")
        print(f"Model parameters: {self.model.count_params():,}")
        
        return self.model
    
    def load_data(self):
        """Load processed sequence data"""
        
        print("Loading balanced sequence data...")
        
        try:
            data_path = 'data'
                
            X_train = np.load(os.path.join(data_path, 'X_train.npy'), allow_pickle=True)
            X_val = np.load(os.path.join(data_path, 'X_val.npy'), allow_pickle=True)
            X_test = np.load(os.path.join(data_path, 'X_test.npy'), allow_pickle=True)
            y_train = np.load(os.path.join(data_path, 'y_train.npy'), allow_pickle=True)
            y_val = np.load(os.path.join(data_path, 'y_val.npy'), allow_pickle=True)
            y_test = np.load(os.path.join(data_path, 'y_test.npy'), allow_pickle=True)
            
            # Prepare multi-output labels for enhanced CRPS
            y_train_dict = {
                'attack_prob': y_train.astype(np.float32),
                'q10': y_train.astype(np.float32),
                'q50': y_train.astype(np.float32),
                'q90': y_train.astype(np.float32)
            }
            
            y_val_dict = {
                'attack_prob': y_val.astype(np.float32),
                'q10': y_val.astype(np.float32),
                'q50': y_val.astype(np.float32),
                'q90': y_val.astype(np.float32)
            }
            
            print(f"✅ Balanced data loaded:")
            print(f"  Training: {X_train.shape}")
            print(f"  Validation: {X_val.shape}")
            print(f"  Test: {X_test.shape}")
            
            return X_train, X_val, X_test, y_train_dict, y_val_dict, y_test
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None, None, None, None, None, None
    
    def train_model(self, X_train, X_val, y_train, y_val, epochs=25, batch_size=32):
        """Train the model with improved settings"""
        
        print(f"Training improved CNN-CRPS model for maximum {epochs} epochs...")
        
        # Enhanced callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=10, 
                restore_best_weights=True, 
                verbose=1,
                mode='min',
                min_delta=0.001
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.3, 
                patience=5, 
                min_lr=1e-6, 
                verbose=1,
                mode='min',
                min_delta=0.0005
            ),
            keras.callbacks.ModelCheckpoint(
                filepath=os.path.join(self.model_save_path, 'best_balanced_cnn_crps.h5'),
                monitor='val_loss',
                save_best_only=True,
                verbose=1,
                mode='min'
            )
        ]
        
        # Train model with smaller batch size for better generalization
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
            shuffle=True
        )
        
        print("✅ Training completed!")
        return self.history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate model with enhanced CRPS metrics"""
        
        print("Evaluating improved CNN-CRPS model...")
        
        # Predictions
        predictions = self.model.predict(X_test, verbose=0)
        y_pred_prob = predictions['attack_prob'].flatten()
        y_pred = (y_pred_prob > 0.5).astype(int)
        
        # Standard metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_test, y_pred_prob)
        }
        
        # Enhanced CRPS metrics
        q10_pred = predictions['q10'].flatten()
        q50_pred = predictions['q50'].flatten()
        q90_pred = predictions['q90'].flatten()
        
        # Ensure quantile ordering
        q10_pred = np.minimum(q10_pred, q50_pred)
        q90_pred = np.maximum(q50_pred, q90_pred)
        
        # Calculate enhanced CRPS scores
        crps_scores = []
        prediction_intervals = []
        
        for i in range(len(y_test)):
            quantiles = np.array([q10_pred[i], q50_pred[i], q90_pred[i]])
            crps = self.calculate_enhanced_crps(y_test[i], quantiles)
            crps_scores.append(crps)
            
            # Calculate prediction interval coverage
            interval_width = q90_pred[i] - q10_pred[i]
            prediction_intervals.append(interval_width)
        
        crps_scores = np.array(crps_scores)
        prediction_intervals = np.array(prediction_intervals)
        
        # Enhanced CRPS-based classification using adaptive threshold
        crps_threshold = np.percentile(crps_scores, 50)  # Use median as threshold
        y_pred_crps = (crps_scores < crps_threshold).astype(int)
        
        # Calculate prediction interval coverage
        coverage_80 = np.mean((y_test >= q10_pred) & (y_test <= q90_pred))
        
        crps_metrics = {
            'crps_accuracy': accuracy_score(y_test, y_pred_crps),
            'crps_precision': precision_score(y_test, y_pred_crps, zero_division=0),
            'crps_recall': recall_score(y_test, y_pred_crps, zero_division=0),
            'crps_f1': f1_score(y_test, y_pred_crps, zero_division=0),
            'mean_crps': np.mean(crps_scores),
            'std_crps': np.std(crps_scores),
            'crps_threshold': crps_threshold,
            'prediction_interval_coverage': coverage_80,
            'mean_interval_width': np.mean(prediction_intervals),
            'crps_reliability': 1 - np.abs(coverage_80 - 0.8)  # How close to 80% coverage
        }
        
        print("\n" + "="*60)
        print("IMPROVED CNN-CRPS MODEL EVALUATION - BALANCED DATASET")
        print("="*60)
        print("🎯 Standard Classification Metrics:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  AUC-ROC: {metrics['auc_roc']:.4f}")
        
        print("\n📊 Enhanced CRPS Metrics:")
        print(f"  CRPS Accuracy: {crps_metrics['crps_accuracy']:.4f}")
        print(f"  CRPS Precision: {crps_metrics['crps_precision']:.4f}")
        print(f"  CRPS Recall: {crps_metrics['crps_recall']:.4f}")
        print(f"  CRPS F1-Score: {crps_metrics['crps_f1']:.4f}")
        
        print("\n📈 Uncertainty Quantification:")
        print(f"  Mean CRPS: {crps_metrics['mean_crps']:.4f}")
        print(f"  Std CRPS: {crps_metrics['std_crps']:.4f}")
        print(f"  Prediction Interval Coverage: {crps_metrics['prediction_interval_coverage']:.4f}")
        print(f"  Mean Interval Width: {crps_metrics['mean_interval_width']:.4f}")
        print(f"  CRPS Reliability: {crps_metrics['crps_reliability']:.4f}")
        print("="*60)
        
        # Combine metrics
        all_metrics = {**metrics, **crps_metrics}
        
        return all_metrics, y_pred_prob, crps_scores
    
    def calculate_enhanced_crps(self, y_true, quantiles):
        """Calculate enhanced CRPS for a single prediction"""
        q10, q50, q90 = quantiles
        
        # Enhanced CRPS calculation with proper weighting
        interval_score = (q90 - q10) * 0.8  # 80% prediction interval
        
        # Penalties for being outside the interval
        if y_true < q10:
            interval_score += 2 * (q10 - y_true) * 0.1  # Lower tail penalty
        elif y_true > q90:
            interval_score += 2 * (y_true - q90) * 0.1  # Upper tail penalty
        
        # Median accuracy component
        median_error = abs(q50 - y_true)
        
        # Combined CRPS score
        crps = 0.6 * interval_score + 0.4 * median_error
        
        return crps
    
    def create_plots(self, history, metrics, y_test, y_pred_prob, crps_scores):
        """Create enhanced visualization plots"""
        
        print("Creating improved CNN-CRPS visualization plots...")
        
        # 1. Enhanced Training History Dashboard
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Enhanced CNN-CRPS Model - Balanced Dataset Training', fontsize=16, fontweight='bold')
        
        # Total Loss
        axes[0, 0].plot(history.history['loss'], label='Training Loss', linewidth=2, color='#e74c3c')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2, color='#3498db')
        axes[0, 0].set_title('Total Loss', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Attack Probability Accuracy
        axes[0, 1].plot(history.history['attack_prob_accuracy'], label='Training Accuracy', linewidth=2, color='#27ae60')
        axes[0, 1].plot(history.history['val_attack_prob_accuracy'], label='Validation Accuracy', linewidth=2, color='#f39c12')
        axes[0, 1].set_title('Classification Accuracy', fontweight='bold')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Learning Rate
        if 'lr' in history.history:
            axes[0, 2].plot(history.history['lr'], label='Learning Rate', linewidth=2, color='#9b59b6')
            axes[0, 2].set_title('Learning Rate Schedule', fontweight='bold')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Learning Rate')
            axes[0, 2].set_yscale('log')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        else:
            axes[0, 2].plot(history.history['attack_prob_loss'], label='Training', linewidth=2, color='#9b59b6')
            axes[0, 2].plot(history.history['val_attack_prob_loss'], label='Validation', linewidth=2, color='#e67e22')
            axes[0, 2].set_title('Classification Loss', fontweight='bold')
            axes[0, 2].set_xlabel('Epoch')
            axes[0, 2].set_ylabel('Loss')
            axes[0, 2].legend()
            axes[0, 2].grid(True, alpha=0.3)
        
        # Quantile Losses
        quantiles = ['q10', 'q50', 'q90']
        colors = ['#1abc9c', '#34495e', '#e74c3c']
        
        for i, (q, color) in enumerate(zip(quantiles, colors)):
            axes[1, i].plot(history.history[f'{q}_loss'], label=f'Training {q.upper()}', linewidth=2, color=color)
            axes[1, i].plot(history.history[f'val_{q}_loss'], label=f'Validation {q.upper()}', linewidth=2, color=color, alpha=0.7)
            axes[1, i].set_title(f'{q.upper()} Quantile Loss', fontweight='bold')
            axes[1, i].set_xlabel('Epoch')
            axes[1, i].set_ylabel('Loss')
            axes[1, i].legend()
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_save_path, 'balanced_cnn_crps_training.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Enhanced Confusion Matrix
        y_pred_binary = (y_pred_prob > 0.5).astype(int)
        cm = confusion_matrix(y_test, y_pred_binary)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Normal', 'DDoS'], 
                   yticklabels=['Normal', 'DDoS'],
                   cbar_kws={'label': 'Count'})
        plt.title('Confusion Matrix - Balanced CNN-CRPS Model\nBalanced CICIDS2017 Dataset', fontsize=14, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        
        plt.savefig(os.path.join(self.plots_save_path, 'balanced_confusion_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Enhanced ROC Curve
        fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, label=f'Balanced CNN-CRPS (AUC = {metrics["auc_roc"]:.3f})', linewidth=3, color='#e74c3c')
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=2, alpha=0.7)
        plt.fill_between(fpr, tpr, alpha=0.3, color='#e74c3c')
        
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Balanced CNN-CRPS Model\nBalanced CICIDS2017 Dataset', fontsize=14, fontweight='bold', pad=20)
        plt.legend(fontsize=12)
        plt.grid(True, alpha=0.3)
        
        plt.savefig(os.path.join(self.plots_save_path, 'balanced_roc_curve.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Enhanced CRPS Analysis
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # CRPS Distribution
        ax1.hist(crps_scores, bins=50, alpha=0.7, color='#3498db', edgecolor='black')
        ax1.axvline(metrics['crps_threshold'], color='red', linestyle='--', linewidth=2, 
                   label=f'CRPS Threshold: {metrics["crps_threshold"]:.3f}')
        ax1.set_xlabel('CRPS Score', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('CRPS Score Distribution', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # CRPS vs True Labels
        normal_crps = crps_scores[y_test == 0]
        attack_crps = crps_scores[y_test == 1]
        
        ax2.boxplot([normal_crps, attack_crps], labels=['Normal', 'DDoS'])
        ax2.set_ylabel('CRPS Score', fontsize=12)
        ax2.set_title('CRPS Scores by Class', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_save_path, 'balanced_crps_analysis.png'), dpi=300, bbox_inches='tight')
        plt.close()
        
        # 5. Save enhanced metrics
        metrics_df = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC', 
                      'CRPS_Accuracy', 'CRPS_Precision', 'CRPS_Recall', 'CRPS_F1_Score', 
                      'Mean_CRPS', 'Std_CRPS', 'CRPS_Threshold', 'Prediction_Interval_Coverage',
                      'Mean_Interval_Width', 'CRPS_Reliability'],
            'Value': [metrics['accuracy'], metrics['precision'], metrics['recall'], 
                     metrics['f1_score'], metrics['auc_roc'], metrics['crps_accuracy'],
                     metrics['crps_precision'], metrics['crps_recall'], metrics['crps_f1'],
                     metrics['mean_crps'], metrics['std_crps'], metrics['crps_threshold'],
                     metrics['prediction_interval_coverage'], metrics['mean_interval_width'],
                     metrics['crps_reliability']]
        })
        
        metrics_df.to_csv(os.path.join(self.plots_save_path, 'balanced_evaluation_metrics.csv'), index=False)
        
        print("✅ Enhanced CNN-CRPS plots created successfully!")

def main():
    """Main training function"""
    
    print("="*60)
    print("IMPROVED CNN-CRPS MODEL - BALANCED DATASET")
    print("="*60)
    
    # Initialize model
    model_trainer = ImprovedCNNCRPSModel()
    
    # Load data
    X_train, X_val, X_test, y_train_dict, y_val_dict, y_test = model_trainer.load_data()
    
    if X_train is not None:
        print("✅ Balanced data loaded successfully!")
            
        # Build model
        model_trainer.input_shape = (X_train.shape[1], X_train.shape[2])
        model_trainer.build_model()
            
        # Train model
        history = model_trainer.train_model(X_train, X_val, y_train_dict, y_val_dict, epochs=25)
            
        # Evaluate model
        metrics, y_pred_prob, crps_scores = model_trainer.evaluate_model(X_test, y_test)
            
        # Create plots
        model_trainer.create_plots(history, metrics, y_test, y_pred_prob, crps_scores)
            
        # Save model
        model_trainer.model.save(os.path.join(model_trainer.model_save_path, 'balanced_cnn_crps_model.keras'))
        
        print("\n" + "="*60)
        print("🎉 IMPROVED CNN-CRPS TRAINING COMPLETED!")
        print("="*60)
        print("✅ Balanced CNN-CRPS model trained with reduced overfitting")
        print("✅ Enhanced CRPS uncertainty quantification")
        print("✅ Comprehensive evaluation metrics generated")
        print("✅ Model saved in Keras format")
        
        print(f"\n📊 Final Results:")
        print(f"  Classification Accuracy: {metrics['accuracy']:.1%}")
        print(f"  CRPS Accuracy: {metrics['crps_accuracy']:.1%}")
        print(f"  Prediction Interval Coverage: {metrics['prediction_interval_coverage']:.1%}")
        print(f"  CRPS Reliability: {metrics['crps_reliability']:.1%}")
        
    else:
        print("❌ Failed to load data. Please run preprocessing first.")

if __name__ == "__main__":
    main()
