import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Deep Learning imports
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class DeepLearningTrainer:
    def __init__(self, processed_data_path='processed_wind_data.pkl'):
        """Initialize with processed data"""
        with open(processed_data_path, 'rb') as f:
            self.data = pickle.load(f)
        
        self.X_train = self.data['X_train']
        self.X_val = self.data['X_val']
        self.X_test = self.data['X_test']
        self.y_train = self.data['y_train']
        self.y_val = self.data['y_val']
        self.y_test = self.data['y_test']
        self.loc_train = self.data['loc_train']
        self.loc_val = self.data['loc_val']
        self.loc_test = self.data['loc_test']
        
        self.models = {}
        self.predictions = {}
        self.metrics = {}
        
    def prepare_sequences(self, X, y, loc_data, sequence_length=24):
        """Prepare sequences for LSTM/GRU models"""
        sequences_X = []
        sequences_y = []
        
        # Group by location to maintain time series structure
        for location in range(1, 5):
            if len(y) == len(self.loc_train):
                loc_mask = self.loc_train == location
            elif len(y) == len(self.loc_val):
                loc_mask = self.loc_val == location
            else:
                loc_mask = self.loc_test == location
            
            X_loc = X[loc_mask].values
            y_loc = y[loc_mask].values if hasattr(y, 'values') else y[loc_mask]
            
            for i in range(sequence_length, len(X_loc)):
                sequences_X.append(X_loc[i-sequence_length:i])
                sequences_y.append(y_loc[i])
        
        return np.array(sequences_X), np.array(sequences_y)
    
    def train_lstm_model(self, sequence_length=24, epochs=20, batch_size=32):
        """Train LSTM model"""
        print("Training LSTM Model...")
        
        # Prepare sequences
        X_train_seq, y_train_seq = self.prepare_sequences(self.X_train, self.y_train, self.loc_train, sequence_length)
        X_val_seq, y_val_seq = self.prepare_sequences(self.X_val, self.y_val, self.loc_val, sequence_length)
        
        print(f"Training sequences shape: {X_train_seq.shape}")
        print(f"Validation sequences shape: {X_val_seq.shape}")
        
        # Build LSTM model
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(sequence_length, self.X_train.shape[1])),
            Dropout(0.2),
            BatchNormalization(),
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), 
                     loss='mse', 
                     metrics=['mae'])
        
        # Callbacks
        early_stopping = EarlyStopping(patience=5, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(factor=0.5, patience=3)
        
        # Train model
        history = model.fit(X_train_seq, y_train_seq,
                           validation_data=(X_val_seq, y_val_seq),
                           epochs=epochs,
                           batch_size=batch_size,
                           callbacks=[early_stopping, reduce_lr],
                           verbose=1)
        
        self.models['LSTM'] = model
        
        # Evaluate
        y_pred = model.predict(X_val_seq).flatten()
        self._calculate_metrics('LSTM', y_val_seq, y_pred)
        
        print(f"LSTM Training completed! Best Val Loss: {min(history.history['val_loss']):.4f}")
        return model, history
    
    def train_gru_model(self, sequence_length=24, epochs=20, batch_size=32):
        """Train GRU model"""
        print("Training GRU Model...")
        
        # Prepare sequences
        X_train_seq, y_train_seq = self.prepare_sequences(self.X_train, self.y_train, self.loc_train, sequence_length)
        X_val_seq, y_val_seq = self.prepare_sequences(self.X_val, self.y_val, self.loc_val, sequence_length)
        
        print(f"Training sequences shape: {X_train_seq.shape}")
        print(f"Validation sequences shape: {X_val_seq.shape}")
        
        # Build GRU model
        model = Sequential([
            GRU(64, return_sequences=True, input_shape=(sequence_length, self.X_train.shape[1])),
            Dropout(0.2),
            BatchNormalization(),
            GRU(32, return_sequences=False),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(optimizer=Adam(learning_rate=0.001), 
                     loss='mse', 
                     metrics=['mae'])
        
        # Callbacks
        early_stopping = EarlyStopping(patience=5, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(factor=0.5, patience=3)
        
        # Train model
        history = model.fit(X_train_seq, y_train_seq,
                           validation_data=(X_val_seq, y_val_seq),
                           epochs=epochs,
                           batch_size=batch_size,
                           callbacks=[early_stopping, reduce_lr],
                           verbose=1)
        
        self.models['GRU'] = model
        
        # Evaluate
        y_pred = model.predict(X_val_seq).flatten()
        self._calculate_metrics('GRU', y_val_seq, y_pred)
        
        print(f"GRU Training completed! Best Val Loss: {min(history.history['val_loss']):.4f}")
        return model, history
    
    def _calculate_metrics(self, model_name, y_true, y_pred):
        """Calculate and store evaluation metrics"""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        self.metrics[model_name] = {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }
    
    def print_metrics_summary(self):
        """Print summary of all model metrics"""
        print("\n" + "="*80)
        print("DEEP LEARNING MODEL PERFORMANCE SUMMARY")
        print("="*80)
        
        metrics_df = pd.DataFrame(self.metrics).T
        
        # Sort by RMSE (lower is better)
        metrics_df = metrics_df.sort_values('RMSE')
        
        print(metrics_df.round(4))
        
        print(f"\n🏆 Best Model by RMSE: {metrics_df.index[0]}")
        print(f"🏆 Best Model by R²: {metrics_df.sort_values('R2', ascending=False).index[0]}")
        print(f"🏆 Best Model by MAE: {metrics_df.sort_values('MAE').index[0]}")
    
    def save_models(self, filename='deep_learning_models.pkl'):
        """Save all trained models"""
        save_data = {
            'models': self.models,
            'predictions': self.predictions,
            'metrics': self.metrics
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"Deep learning models saved to {filename}")

if __name__ == "__main__":
    # Initialize trainer
    trainer = DeepLearningTrainer()
    
    print("Starting Deep Learning model training...")
    print("="*80)
    
    # Train models
    trainer.train_lstm_model(epochs=15)  # Reduced epochs for faster training
    trainer.train_gru_model(epochs=15)
    
    # Print results
    trainer.print_metrics_summary()
    
    # Save models
    trainer.save_models()
    
    print("\n" + "="*80)
    print("DEEP LEARNING MODEL TRAINING COMPLETED!")
    print("="*80)
