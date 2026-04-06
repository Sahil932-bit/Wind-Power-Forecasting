import numpy as np
import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

# ML imports
from xgboost import XGBRegressor
import lightgbm as lgb
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Explainability imports
import shap

# Set random seeds for reproducibility
np.random.seed(42)

class WindPowerModelTrainer:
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
        
    def train_xgboost_model(self):
        """Train XGBoost model"""
        print("Training XGBoost Model...")
        
        model = XGBRegressor(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1
        )
        
        # Train model
        model.fit(self.X_train, self.y_train)
        
        self.models['XGBoost'] = model
        
        # Evaluate
        y_pred = model.predict(self.X_val)
        self._calculate_metrics('XGBoost', self.y_val, y_pred)
        
        print(f"XGBoost Training completed!")
        return model
    
    def train_lightgbm_model(self):
        """Train LightGBM model"""
        print("Training LightGBM Model...")
        
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.01,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        # Train model
        model.fit(self.X_train, self.y_train)
        
        self.models['LightGBM'] = model
        
        # Evaluate
        y_pred = model.predict(self.X_val)
        self._calculate_metrics('LightGBM', self.y_val, y_pred)
        
        print(f"LightGBM Training completed!")
        return model
    
    def train_isolation_forest(self):
        """Train Isolation Forest for anomaly detection"""
        print("Training Isolation Forest for Anomaly Detection...")
        
        # Train on all training data
        model = IsolationForest(
            contamination=0.05,  # Assume 5% anomalies
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(self.X_train)
        
        # Predict anomalies
        train_anomalies = model.predict(self.X_train)
        val_anomalies = model.predict(self.X_val)
        test_anomalies = model.predict(self.X_test)
        
        # Convert to binary (1 = normal, -1 = anomaly)
        train_anomaly_mask = train_anomalies == -1
        val_anomaly_mask = val_anomalies == -1
        test_anomaly_mask = test_anomalies == -1
        
        self.models['IsolationForest'] = model
        
        # Store anomaly information
        anomaly_info = {
            'train_anomaly_rate': train_anomaly_mask.mean(),
            'val_anomaly_rate': val_anomaly_mask.mean(),
            'test_anomaly_rate': test_anomaly_mask.mean(),
            'train_anomaly_indices': np.where(train_anomaly_mask)[0],
            'val_anomaly_indices': np.where(val_anomaly_mask)[0],
            'test_anomaly_indices': np.where(test_anomaly_mask)[0]
        }
        
        self.predictions['IsolationForest'] = anomaly_info
        
        print(f"Isolation Forest completed!")
        print(f"  Train anomaly rate: {anomaly_info['train_anomaly_rate']:.2%}")
        print(f"  Val anomaly rate: {anomaly_info['val_anomaly_rate']:.2%}")
        print(f"  Test anomaly rate: {anomaly_info['test_anomaly_rate']:.2%}")
        
        return model
    
    def calculate_shap_values(self, model_name='XGBoost'):
        """Calculate SHAP values for model explainability"""
        print(f"Calculating SHAP values for {model_name}...")
        
        if model_name not in self.models:
            print(f"Model {model_name} not trained yet!")
            return None
        
        model = self.models[model_name]
        
        # Create SHAP explainer
        if model_name in ['XGBoost', 'LightGBM']:
            explainer = shap.TreeExplainer(model)
        else:
            # For other models, use KernelExplainer (slower but general)
            explainer = shap.KernelExplainer(model.predict, self.X_train.sample(100))
        
        # Calculate SHAP values (use sample for faster computation)
        sample_data = self.X_val.sample(200)
        shap_values = explainer.shap_values(sample_data)
        
        # Store SHAP results
        shap_results = {
            'explainer': explainer,
            'shap_values': shap_values,
            'sample_data': sample_data,
            'feature_names': self.X_train.columns.tolist()
        }
        
        self.predictions['SHAP'] = shap_results
        
        print(f"SHAP values calculated for {model_name}!")
        return shap_results
    
    def _calculate_metrics(self, model_name, y_true, y_pred):
        """Calculate and store evaluation metrics"""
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
        print("MODEL PERFORMANCE SUMMARY")
        print("="*80)
        
        metrics_df = pd.DataFrame(self.metrics).T
        
        # Sort by RMSE (lower is better)
        metrics_df = metrics_df.sort_values('RMSE')
        
        print(metrics_df.round(4))
        
        print(f"\n🏆 Best Model by RMSE: {metrics_df.index[0]}")
        print(f"🏆 Best Model by R²: {metrics_df.sort_values('R2', ascending=False).index[0]}")
        print(f"🏆 Best Model by MAE: {metrics_df.sort_values('MAE').index[0]}")
    
    def save_models(self, filename='trained_models.pkl'):
        """Save all trained models"""
        save_data = {
            'models': self.models,
            'predictions': self.predictions,
            'metrics': self.metrics
        }
        
        with open(filename, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"All models saved to {filename}")
    
    def load_models(self, filename='trained_models.pkl'):
        """Load trained models"""
        with open(filename, 'rb') as f:
            save_data = pickle.load(f)
        
        self.models = save_data['models']
        self.predictions = save_data['predictions']
        self.metrics = save_data['metrics']
        
        print(f"Models loaded from {filename}")

if __name__ == "__main__":
    # Initialize trainer
    trainer = WindPowerModelTrainer()
    
    print("Starting ML model training...")
    print("="*80)
    
    # Train all models
    trainer.train_xgboost_model()
    trainer.train_lightgbm_model()
    trainer.train_isolation_forest()
    
    # Calculate SHAP values for best model
    trainer.calculate_shap_values('XGBoost')
    
    # Print results
    trainer.print_metrics_summary()
    
    # Save models
    trainer.save_models()
    
    print("\n" + "="*80)
    print("ML MODEL TRAINING COMPLETED!")
    print("="*80)
