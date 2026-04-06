import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        """Initialize evaluator by loading trained models"""
        self.load_models()
        self.load_processed_data()
        
    def load_models(self):
        """Load all trained models"""
        try:
            with open('trained_models.pkl', 'rb') as f:
                self.ml_models_data = pickle.load(f)
        except FileNotFoundError:
            print("ML models not found. Please run ml_models_simple.py first.")
            self.ml_models_data = None
            
        try:
            with open('deep_learning_models.pkl', 'rb') as f:
                self.dl_models_data = pickle.load(f)
        except FileNotFoundError:
            print("Deep learning models not found. Please run deep_learning_models.py first.")
            self.dl_models_data = None
    
    def load_processed_data(self):
        """Load processed data for evaluation"""
        with open('processed_wind_data.pkl', 'rb') as f:
            self.data = pickle.load(f)
        
        self.X_test = self.data['X_test']
        self.y_test = self.data['y_test']
        self.loc_test = self.data['loc_test']
    
    def evaluate_all_models(self):
        """Evaluate all models on test set"""
        print("="*80)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*80)
        
        all_results = {}
        
        # Evaluate ML models
        if self.ml_models_data:
            ml_results = self.evaluate_ml_models()
            all_results.update(ml_results)
        
        # Evaluate Deep Learning models
        if self.dl_models_data:
            dl_results = self.evaluate_dl_models()
            all_results.update(dl_results)
        
        # Create comprehensive comparison
        self.create_comparison_table(all_results)
        self.generate_evaluation_plots(all_results)
        
        return all_results
    
    def evaluate_ml_models(self):
        """Evaluate machine learning models"""
        print("\n📊 Evaluating Machine Learning Models...")
        
        results = {}
        models = self.ml_models_data['models']
        
        for model_name, model in models.items():
            if model_name in ['XGBoost', 'LightGBM']:
                y_pred = model.predict(self.X_test)
                metrics = self.calculate_metrics(self.y_test, y_pred, model_name)
                results[model_name] = metrics
                print(f"✅ {model_name}: RMSE = {metrics['RMSE']:.4f}, R² = {metrics['R2']:.4f}")
        
        return results
    
    def evaluate_dl_models(self):
        """Evaluate deep learning models"""
        print("\n🧠 Evaluating Deep Learning Models...")
        
        results = {}
        models = self.dl_models_data['models']
        
        # Prepare sequences for test set
        sequence_length = 24
        X_test_seq, y_test_seq = self.prepare_test_sequences(sequence_length)
        
        for model_name, model in models.items():
            if model_name in ['LSTM', 'GRU']:
                y_pred = model.predict(X_test_seq).flatten()
                metrics = self.calculate_metrics(y_test_seq, y_pred, model_name)
                results[model_name] = metrics
                print(f"✅ {model_name}: RMSE = {metrics['RMSE']:.4f}, R² = {metrics['R2']:.4f}")
        
        return results
    
    def prepare_test_sequences(self, sequence_length=24):
        """Prepare sequences for deep learning models"""
        sequences_X = []
        sequences_y = []
        
        for location in range(1, 5):
            loc_mask = self.loc_test == location
            X_loc = self.X_test[loc_mask].values
            y_loc = self.y_test[loc_mask].values
            
            for i in range(sequence_length, len(X_loc)):
                sequences_X.append(X_loc[i-sequence_length:i])
                sequences_y.append(y_loc[i])
        
        return np.array(sequences_X), np.array(sequences_y)
    
    def calculate_metrics(self, y_true, y_pred, model_name):
        """Calculate comprehensive metrics"""
        mse = mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
        
        # Additional metrics
        residuals = y_true - y_pred
        bias = np.mean(residuals)
        max_error = np.max(np.abs(residuals))
        
        return {
            'MSE': mse,
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape,
            'Bias': bias,
            'Max_Error': max_error,
            'Predictions': y_pred,
            'Actual': y_true
        }
    
    def create_comparison_table(self, results):
        """Create comprehensive comparison table"""
        print("\n" + "="*80)
        print("🏆 MODEL PERFORMANCE COMPARISON")
        print("="*80)
        
        # Create comparison DataFrame
        comparison_data = {}
        for model_name, metrics in results.items():
            comparison_data[model_name] = {
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'R²': metrics['R2'],
                'MAPE (%)': metrics['MAPE'],
                'Bias': metrics['Bias'],
                'Max Error': metrics['Max_Error']
            }
        
        df = pd.DataFrame(comparison_data).T
        df = df.sort_values('RMSE')
        
        print(df.round(4))
        
        # Rankings
        print(f"\n🥇 Best Model (RMSE): {df.index[0]}")
        print(f"🥇 Best Model (R²): {df.sort_values('R²', ascending=False).index[0]}")
        print(f"🥇 Best Model (MAE): {df.sort_values('MAE').index[0]}")
        print(f"🥇 Best Model (MAPE): {df.sort_values('MAPE (%)').index[0]}")
        
        return df
    
    def generate_evaluation_plots(self, results):
        """Generate comprehensive evaluation plots"""
        print("\n📊 Generating evaluation plots...")
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Model Evaluation Dashboard', fontsize=16, fontweight='bold')
        
        # Plot 1: RMSE Comparison
        rmse_values = [results[model]['RMSE'] for model in results.keys()]
        model_names = list(results.keys())
        axes[0, 0].bar(model_names, rmse_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot 2: R² Comparison
        r2_values = [results[model]['R2'] for model in results.keys()]
        axes[0, 1].bar(model_names, r2_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[0, 1].set_title('R² Comparison (Higher is Better)')
        axes[0, 1].set_ylabel('R²')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot 3: Prediction vs Actual (Best Model)
        best_model = min(results.keys(), key=lambda x: results[x]['RMSE'])
        y_true = results[best_model]['Actual']
        y_pred = results[best_model]['Predictions']
        
        sample_size = min(1000, len(y_true))
        indices = np.random.choice(len(y_true), sample_size, replace=False)
        
        axes[0, 2].scatter(y_true[indices], y_pred[indices], alpha=0.5, s=1)
        axes[0, 2].plot([0, 1], [0, 1], 'r--', linewidth=2)
        axes[0, 2].set_title(f'Prediction vs Actual ({best_model})')
        axes[0, 2].set_xlabel('Actual Power')
        axes[0, 2].set_ylabel('Predicted Power')
        
        # Plot 4: Residual Analysis
        residuals = y_true - y_pred
        axes[1, 0].hist(residuals[indices], bins=50, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title(f'Residual Distribution ({best_model})')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        axes[1, 0].axvline(0, color='red', linestyle='--', linewidth=2)
        
        # Plot 5: Error by Power Level
        power_bins = pd.cut(y_true[indices], bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
        error_by_bin = []
        bin_labels = []
        
        for bin_label in power_bins.categories:
            mask = power_bins == bin_label
            if mask.sum() > 0:
                error_by_bin.append(np.mean(np.abs(residuals[indices][mask])))
                bin_labels.append(bin_label)
        
        axes[1, 1].bar(bin_labels, error_by_bin, color='skyblue', edgecolor='black')
        axes[1, 1].set_title(f'MAE by Power Level ({best_model})')
        axes[1, 1].set_ylabel('Mean Absolute Error')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        # Plot 6: Time Series Sample
        time_indices = indices[:200]  # First 200 samples
        axes[1, 2].plot(time_indices, y_true[time_indices], label='Actual', alpha=0.7)
        axes[1, 2].plot(time_indices, y_pred[time_indices], label='Predicted', alpha=0.7)
        axes[1, 2].set_title(f'Time Series Sample ({best_model})')
        axes[1, 2].set_xlabel('Sample Index')
        axes[1, 2].set_ylabel('Power')
        axes[1, 2].legend()
        
        plt.tight_layout()
        plt.savefig('model_evaluation_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Evaluation plots saved to 'model_evaluation_dashboard.png'")
    
    def location_specific_evaluation(self):
        """Evaluate models by location"""
        print("\n📍 Location-Specific Evaluation")
        print("="*50)
        
        if not self.ml_models_data:
            print("ML models not available for location evaluation")
            return
        
        best_model = self.ml_models_data['models']['XGBoost']
        
        location_results = {}
        for location in range(1, 5):
            loc_mask = self.loc_test == location
            X_loc = self.X_test[loc_mask]
            y_loc = self.y_test[loc_mask]
            
            y_pred = best_model.predict(X_loc)
            metrics = self.calculate_metrics(y_loc, y_pred, f'Location_{location}')
            location_results[f'Location_{location}'] = metrics
            
            print(f"📍 Location {location}: RMSE = {metrics['RMSE']:.4f}, R² = {metrics['R2']:.4f}")
        
        return location_results
    
    def error_analysis(self):
        """Detailed error analysis"""
        print("\n🔍 Detailed Error Analysis")
        print("="*50)
        
        if not self.ml_models_data:
            print("ML models not available for error analysis")
            return
        
        best_model = self.ml_models_data['models']['XGBoost']
        y_pred = best_model.predict(self.X_test)
        residuals = self.y_test - y_pred
        
        analysis = {
            'Mean Residual': np.mean(residuals),
            'Std Residual': np.std(residuals),
            'Skewness': pd.Series(residuals).skew(),
            'Kurtosis': pd.Series(residuals).kurtosis(),
            'Q1 (25%)': np.percentile(residuals, 25),
            'Median (50%)': np.percentile(residuals, 50),
            'Q3 (75%)': np.percentile(residuals, 75),
            'IQR': np.percentile(residuals, 75) - np.percentile(residuals, 25)
        }
        
        for metric, value in analysis.items():
            print(f"📊 {metric}: {value:.4f}")
        
        return analysis
    
    def generate_evaluation_report(self):
        """Generate comprehensive evaluation report"""
        print("📋 Generating Comprehensive Evaluation Report...")
        
        # Evaluate all models
        all_results = self.evaluate_all_models()
        
        # Location-specific evaluation
        location_results = self.location_specific_evaluation()
        
        # Error analysis
        error_analysis = self.error_analysis()
        
        # Save comprehensive report
        report = {
            'overall_results': all_results,
            'location_results': location_results,
            'error_analysis': error_analysis,
            'summary': {
                'best_overall_model': min(all_results.keys(), key=lambda x: all_results[x]['RMSE']),
                'best_r2_model': max(all_results.keys(), key=lambda x: all_results[x]['R2']),
                'total_test_samples': len(self.y_test),
                'evaluation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
            }
        }
        
        with open('evaluation_report.pkl', 'wb') as f:
            pickle.dump(report, f)
        
        print("\n" + "="*80)
        print("📊 EVALUATION SUMMARY")
        print("="*80)
        print(f"🏆 Best Overall Model: {report['summary']['best_overall_model']}")
        print(f"🏆 Best R² Model: {report['summary']['best_r2_model']}")
        print(f"📊 Test Samples: {report['summary']['total_test_samples']:,}")
        print(f"📅 Evaluation Date: {report['summary']['evaluation_date']}")
        print(f"💾 Report saved to: evaluation_report.pkl")
        
        return report

if __name__ == "__main__":
    evaluator = ModelEvaluator()
    report = evaluator.generate_evaluation_report()
