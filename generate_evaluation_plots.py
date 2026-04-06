import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class ModelEvaluationVisualizer:
    def __init__(self):
        """Initialize visualizer with trained models"""
        self.load_data()
        
    def load_data(self):
        """Load models and data"""
        with open('trained_models.pkl', 'rb') as f:
            self.ml_models = pickle.load(f)
        
        with open('deep_learning_models.pkl', 'rb') as f:
            self.dl_models = pickle.load(f)
        
        with open('processed_wind_data.pkl', 'rb') as f:
            self.data = pickle.load(f)
        
        self.X_test = self.data['X_test']
        self.y_test = self.data['y_test']
        self.loc_test = self.data['loc_test']
        
    def generate_all_visualizations(self):
        """Generate all evaluation visualizations"""
        print("🎨 Generating Model Evaluation Visualizations...")
        
        # Get predictions for all models
        predictions = self.get_all_predictions()
        
        # Generate individual plots
        self.plot_model_comparison(predictions)
        self.plot_prediction_vs_actual(predictions)
        self.plot_residual_analysis(predictions)
        self.plot_location_performance(predictions)
        self.plot_error_distribution(predictions)
        self.plot_time_series_sample(predictions)
        self.plot_feature_importance()
        
        print("✅ All visualizations generated successfully!")
        
    def get_all_predictions(self):
        """Get predictions from all models"""
        predictions = {}
        
        # ML models
        for model_name in ['XGBoost', 'LightGBM']:
            if model_name in self.ml_models['models']:
                model = self.ml_models['models'][model_name]
                predictions[model_name] = model.predict(self.X_test)
        
        # DL models (prepare sequences)
        sequence_length = 24
        sequences_X = []
        sequences_y = []
        
        for location in range(1, 5):
            loc_mask = self.loc_test == location
            X_loc = self.X_test[loc_mask].values
            y_loc = self.y_test[loc_mask].values
            
            for i in range(sequence_length, len(X_loc)):
                sequences_X.append(X_loc[i-sequence_length:i])
                sequences_y.append(y_loc[i])
        
        X_test_seq = np.array(sequences_X)
        
        for model_name in ['LSTM', 'GRU']:
            if model_name in self.dl_models['models']:
                model = self.dl_models['models'][model_name]
                predictions[model_name] = model.predict(X_test_seq).flatten()
        
        return predictions
    
    def plot_model_comparison(self, predictions):
        """Plot model performance comparison"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold')
        
        # Calculate metrics for each model
        metrics = {}
        for model_name, y_pred in predictions.items():
            if model_name in ['XGBoost', 'LightGBM']:
                y_true = self.y_test
            else:  # DL models
                # Use sequence data for DL models
                sequence_length = 24
                sequences_y = []
                for location in range(1, 5):
                    loc_mask = self.loc_test == location
                    y_loc = self.y_test[loc_mask].values
                    for i in range(sequence_length, len(y_loc)):
                        sequences_y.append(y_loc[i])
                y_true = np.array(sequences_y)
            
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            metrics[model_name] = {'RMSE': rmse, 'MAE': mae, 'R2': r2}
        
        # Plot RMSE
        models = list(metrics.keys())
        rmse_values = [metrics[m]['RMSE'] for m in models]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        
        axes[0, 0].bar(models, rmse_values, color=colors[:len(models)])
        axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Plot MAE
        mae_values = [metrics[m]['MAE'] for m in models]
        axes[0, 1].bar(models, mae_values, color=colors[:len(models)])
        axes[0, 1].set_title('MAE Comparison (Lower is Better)')
        axes[0, 1].set_ylabel('MAE')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Plot R²
        r2_values = [metrics[m]['R2'] for m in models]
        axes[1, 0].bar(models, r2_values, color=colors[:len(models)])
        axes[1, 0].set_title('R² Comparison (Higher is Better)')
        axes[1, 0].set_ylabel('R²')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Summary table
        metric_df = pd.DataFrame(metrics).T
        axes[1, 1].axis('tight')
        axes[1, 1].axis('off')
        table = axes[1, 1].table(cellText=metric_df.round(4).values,
                                colLabels=metric_df.columns,
                                rowLabels=metric_df.index,
                                cellLoc='center',
                                loc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        axes[1, 1].set_title('Performance Summary', fontsize=12, pad=20)
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_prediction_vs_actual(self, predictions):
        """Plot prediction vs actual scatter plots"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Prediction vs Actual Power', fontsize=16, fontweight='bold')
        
        # Use XGBoost for detailed analysis
        if 'XGBoost' in predictions:
            y_true = self.y_test
            y_pred = predictions['XGBoost']
            
            # Sample for visualization
            sample_size = min(2000, len(y_true))
            indices = np.random.choice(len(y_true), sample_size, replace=False)
            y_true_sample = y_true.iloc[indices] if hasattr(y_true, 'iloc') else y_true[indices]
            y_pred_sample = y_pred[indices]
            
            # Main scatter plot
            axes[0, 0].scatter(y_true_sample, y_pred_sample, alpha=0.6, s=1)
            axes[0, 0].plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect Prediction')
            axes[0, 0].set_xlabel('Actual Power')
            axes[0, 0].set_ylabel('Predicted Power')
            axes[0, 0].set_title('XGBoost: Prediction vs Actual')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Residual plot
            residuals = y_true_sample - y_pred_sample
            axes[0, 1].scatter(y_pred_sample, residuals, alpha=0.6, s=1)
            axes[0, 1].axhline(y=0, color='r', linestyle='--', linewidth=2)
            axes[0, 1].set_xlabel('Predicted Power')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residual Plot')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Histogram of predictions
            axes[1, 0].hist(y_true_sample, bins=50, alpha=0.7, label='Actual', density=True)
            axes[1, 0].hist(y_pred_sample, bins=50, alpha=0.7, label='Predicted', density=True)
            axes[1, 0].set_xlabel('Power')
            axes[1, 0].set_ylabel('Density')
            axes[1, 0].set_title('Distribution Comparison')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
            
            # Error by power level
            power_bins = pd.cut(y_true_sample, bins=5, labels=['Very Low', 'Low', 'Medium', 'High', 'Very High'])
            error_by_bin = []
            bin_labels = []
            
            for bin_label in power_bins.categories:
                mask = power_bins == bin_label
                if mask.sum() > 0:
                    error_by_bin.append(np.mean(np.abs(residuals[mask])))
                    bin_labels.append(bin_label)
            
            axes[1, 1].bar(bin_labels, error_by_bin, color='skyblue', edgecolor='black')
            axes[1, 1].set_title('MAE by Power Level')
            axes[1, 1].set_ylabel('Mean Absolute Error')
            axes[1, 1].tick_params(axis='x', rotation=45)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('prediction_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_residual_analysis(self, predictions):
        """Detailed residual analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Residual Analysis', fontsize=16, fontweight='bold')
        
        if 'XGBoost' in predictions:
            y_true = self.y_test
            y_pred = predictions['XGBoost']
            residuals = y_true - y_pred
            
            # Sample for visualization
            sample_size = min(5000, len(residuals))
            indices = np.random.choice(len(residuals), sample_size, replace=False)
            residuals_sample = residuals.iloc[indices] if hasattr(residuals, 'iloc') else residuals[indices]
            
            # Residual histogram
            axes[0, 0].hist(residuals_sample, bins=50, alpha=0.7, edgecolor='black', density=True)
            axes[0, 0].axvline(0, color='red', linestyle='--', linewidth=2)
            axes[0, 0].axvline(np.mean(residuals_sample), color='green', linestyle='--', linewidth=2, label=f'Mean: {np.mean(residuals_sample):.4f}')
            axes[0, 0].set_xlabel('Residuals')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].set_title('Residual Distribution')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
            
            # Q-Q plot
            from scipy import stats
            stats.probplot(residuals_sample, dist="norm", plot=axes[0, 1])
            axes[0, 1].set_title('Q-Q Plot (Normality Check)')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Residuals vs fitted
            sample_indices = np.random.choice(len(y_pred), min(2000, len(y_pred)), replace=False)
            axes[1, 0].scatter(y_pred[sample_indices], residuals.iloc[sample_indices] if hasattr(residuals, 'iloc') else residuals[sample_indices], 
                             alpha=0.6, s=1)
            axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=2)
            axes[1, 0].set_xlabel('Fitted Values')
            axes[1, 0].set_ylabel('Residuals')
            axes[1, 0].set_title('Residuals vs Fitted')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Scale-Location plot
            sqrt_abs_residuals = np.sqrt(np.abs(residuals_sample))
            axes[1, 1].scatter(y_pred[sample_indices], sqrt_abs_residuals[:len(sample_indices)], 
                             alpha=0.6, s=1)
            axes[1, 1].set_xlabel('Fitted Values')
            axes[1, 1].set_ylabel('√|Residuals|')
            axes[1, 1].set_title('Scale-Location Plot')
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_location_performance(self, predictions):
        """Location-specific performance analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Location-Specific Performance', fontsize=16, fontweight='bold')
        
        if 'XGBoost' in predictions:
            y_pred = predictions['XGBoost']
            
            location_metrics = {}
            for location in range(1, 5):
                loc_mask = self.loc_test == location
                y_loc = self.y_test[loc_mask]
                y_pred_loc = y_pred[loc_mask]
                
                rmse = np.sqrt(mean_squared_error(y_loc, y_pred_loc))
                r2 = r2_score(y_loc, y_pred_loc)
                
                location_metrics[f'Location {location}'] = {'RMSE': rmse, 'R2': r2}
            
            # Bar plot of RMSE by location
            locations = list(location_metrics.keys())
            rmse_values = [location_metrics[loc]['RMSE'] for loc in locations]
            
            axes[0, 0].bar(locations, rmse_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            axes[0, 0].set_title('RMSE by Location')
            axes[0, 0].set_ylabel('RMSE')
            axes[0, 0].tick_params(axis='x', rotation=45)
            axes[0, 0].grid(True, alpha=0.3)
            
            # Bar plot of R² by location
            r2_values = [location_metrics[loc]['R2'] for loc in locations]
            axes[0, 1].bar(locations, r2_values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
            axes[0, 1].set_title('R² by Location')
            axes[0, 1].set_ylabel('R²')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].grid(True, alpha=0.3)
            
            # Scatter plot for best location (Location 1)
            loc1_mask = self.loc_test == 1
            y_loc1 = self.y_test[loc1_mask]
            y_pred_loc1 = y_pred[loc1_mask]
            
            sample_size = min(1000, len(y_loc1))
            indices = np.random.choice(len(y_loc1), sample_size, replace=False)
            
            axes[1, 0].scatter(y_loc1.iloc[indices], y_pred_loc1[indices], alpha=0.6, s=1)
            axes[1, 0].plot([0, 1], [0, 1], 'r--', linewidth=2)
            axes[1, 0].set_xlabel('Actual Power')
            axes[1, 0].set_ylabel('Predicted Power')
            axes[1, 0].set_title('Location 1: Best Performance')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Performance summary table
            metric_df = pd.DataFrame(location_metrics).T
            axes[1, 1].axis('tight')
            axes[1, 1].axis('off')
            table = axes[1, 1].table(cellText=metric_df.round(4).values,
                                    colLabels=metric_df.columns,
                                    rowLabels=metric_df.index,
                                    cellLoc='center',
                                    loc='center')
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            table.scale(1.2, 1.5)
            axes[1, 1].set_title('Location Performance Summary', fontsize=12, pad=20)
        
        plt.tight_layout()
        plt.savefig('location_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_error_distribution(self, predictions):
        """Error distribution analysis"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Error Distribution Analysis', fontsize=16, fontweight='bold')
        
        if 'XGBoost' in predictions:
            y_true = self.y_test
            y_pred = predictions['XGBoost']
            residuals = y_true - y_pred
            
            # Sample for visualization
            sample_size = min(5000, len(residuals))
            indices = np.random.choice(len(residuals), sample_size, replace=False)
            residuals_sample = residuals.iloc[indices] if hasattr(residuals, 'iloc') else residuals[indices]
            
            # Box plot of residuals
            axes[0, 0].boxplot(residuals_sample, vert=True)
            axes[0, 0].set_ylabel('Residuals')
            axes[0, 0].set_title('Residual Box Plot')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Violin plot
            axes[0, 1].violinplot(residuals_sample, vert=True)
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Residual Violin Plot')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Cumulative distribution of errors
            abs_errors = np.abs(residuals_sample)
            sorted_errors = np.sort(abs_errors)
            cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
            
            axes[1, 0].plot(sorted_errors, cumulative, linewidth=2)
            axes[1, 0].set_xlabel('Absolute Error')
            axes[1, 0].set_ylabel('Cumulative Probability')
            axes[1, 0].set_title('Cumulative Error Distribution')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Error statistics
            error_stats = {
                'Mean Error': np.mean(residuals_sample),
                'Std Error': np.std(residuals_sample),
                'Max Error': np.max(np.abs(residuals_sample)),
                '95th Percentile': np.percentile(abs_errors, 95),
                '99th Percentile': np.percentile(abs_errors, 99)
            }
            
            stats_text = '\n'.join([f'{k}: {v:.4f}' for k, v in error_stats.items()])
            axes[1, 1].text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
                           bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
            axes[1, 1].set_xlim(0, 1)
            axes[1, 1].set_ylim(0, 1)
            axes[1, 1].axis('off')
            axes[1, 1].set_title('Error Statistics', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('error_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_time_series_sample(self, predictions):
        """Time series sample visualization"""
        fig, axes = plt.subplots(2, 1, figsize=(15, 10))
        fig.suptitle('Time Series Sample Analysis', fontsize=16, fontweight='bold')
        
        if 'XGBoost' in predictions:
            y_true = self.y_test
            y_pred = predictions['XGBoost']
            
            # Sample 500 consecutive points
            start_idx = np.random.randint(0, len(y_true) - 500)
            end_idx = start_idx + 500
            
            time_indices = range(start_idx, end_idx)
            
            # Plot 1: Time series comparison
            axes[0].plot(time_indices, y_true.iloc[start_idx:end_idx], label='Actual', alpha=0.8, linewidth=1)
            axes[0].plot(time_indices, y_pred[start_idx:end_idx], label='Predicted', alpha=0.8, linewidth=1)
            axes[0].set_xlabel('Time Index')
            axes[0].set_ylabel('Power')
            axes[0].set_title('Time Series: Actual vs Predicted')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
            
            # Plot 2: Error over time
            residuals = y_true.iloc[start_idx:end_idx] - y_pred[start_idx:end_idx]
            axes[1].plot(time_indices, residuals, color='red', alpha=0.8, linewidth=1)
            axes[1].axhline(y=0, color='black', linestyle='--', linewidth=1)
            axes[1].set_xlabel('Time Index')
            axes[1].set_ylabel('Residuals')
            axes[1].set_title('Residuals Over Time')
            axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('time_series_sample.png', dpi=300, bbox_inches='tight')
        plt.show()
        
    def plot_feature_importance(self):
        """Feature importance visualization"""
        if 'XGBoost' in self.ml_models['models']:
            model = self.ml_models['models']['XGBoost']
            
            # Get feature importance
            importance = model.feature_importances_
            feature_names = self.X_test.columns
            
            # Create DataFrame for better handling
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance
            }).sort_values('importance', ascending=False)
            
            # Plot top 20 features
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)
            
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title('Top 20 Most Important Features (XGBoost)')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()

if __name__ == "__main__":
    visualizer = ModelEvaluationVisualizer()
    visualizer.generate_all_visualizations()
    
    print("\n🎨 Generated Visualization Files:")
    print("- model_comparison.png")
    print("- prediction_vs_actual.png")
    print("- residual_analysis.png")
    print("- location_performance.png")
    print("- error_distribution.png")
    print("- time_series_sample.png")
    print("- feature_importance.png")
