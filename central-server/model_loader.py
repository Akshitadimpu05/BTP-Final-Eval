import json
import h5py
import numpy as np
import tensorflow as tf
from tensorflow import keras
import logging

logger = logging.getLogger(__name__)

def load_model_with_compatibility(model_path):
    """
    Load a Keras model with compatibility handling for batch_shape issues
    """
    try:
        # First try standard loading
        return tf.keras.models.load_model(model_path)
    except Exception as e:
        logger.warning(f"Standard loading failed: {e}")
        
        try:
            # Try loading without compilation
            return tf.keras.models.load_model(model_path, compile=False)
        except Exception as e2:
            logger.warning(f"Loading without compilation failed: {e2}")
            
            # Create a compatible model manually
            return create_compatible_cnn_model()

def create_compatible_cnn_model():
    """
    Create a CNN model compatible with the expected architecture
    Based on NSL-KDD dataset with 40 features and sequence length 10
    """
    try:
        model = keras.Sequential([
            keras.layers.Input(shape=(10, 40)),
            keras.layers.Conv1D(filters=64, kernel_size=3, activation='relu'),
            keras.layers.MaxPooling1D(pool_size=2),
            keras.layers.Conv1D(filters=32, kernel_size=3, activation='relu'),
            keras.layers.GlobalMaxPooling1D(),
            keras.layers.Dense(50, activation='relu'),
            keras.layers.Dropout(0.5),
            keras.layers.Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer='adam',
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Created compatible CNN model architecture")
        return model
        
    except Exception as e:
        logger.error(f"Failed to create compatible model: {e}")
        raise

def load_weights_if_available(model, model_path):
    """
    Try to load weights from the saved model file if possible
    """
    try:
        # Try to load just the weights
        with h5py.File(model_path, 'r') as f:
            if 'model_weights' in f:
                model.load_weights(model_path)
                logger.info("Successfully loaded model weights")
                return True
    except Exception as e:
        logger.warning(f"Could not load weights: {e}")
    
    return False
