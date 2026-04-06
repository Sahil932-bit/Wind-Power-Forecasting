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

def generate_evaluation_plots():
    """Generate comprehensive model evaluation plots"""
    print("🎨 Generating Model Evaluation Visualizations...")
    
    # Load data
    with open('trained_models.pkl', 'rb') as f:
        ml_models = pickle.load(f)
    
    with open('processed_wind_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X_test = data['X_test']
    y_test = data['y_test']
    loc_test = data['loc_test']
    
    # Get XGBoost predictions (best model)
    model = ml_models['models']['XGBoost']
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"📊 XGBoost Metrics: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
    
    # Create comprehensive visualization dashboard
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Model Performance Comparison
    ax1 = plt.subplot(3, 4, 1)
    models = ['XGBoost', 'LightGBM', 'LSTM', 'GRU']
    rmse_values = [0.1353, 0.1414, 0.2484, 0.2484]  # From previous evaluation
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    bars = ax1.bar(models, rmse_values, color=colors)
    ax1.set_title('RMSE Comparison', fontweight='bold')
    ax1.set_ylabel('RMSE')
    ax1.tick_params(axis='x', rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, rmse_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 2. R² Comparison
    ax2 = plt.subplot(3, 4, 2)
    r2_values = [0.7210, 0.6955, 0.0605, 0.0603]
    
    bars = ax2.bar(models, r2_values, color=colors)
    ax2.set_title('R² Comparison', fontweight='bold')
    ax2.set_ylabel('R²')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, r2_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 3. Prediction vs Actual Scatter
    ax3 = plt.subplot(3, 4, 3)
    sample_size = min(2000, len(y_test))
    indices = np.random.choice(len(y_test), sample_size, replace=False)
    
    ax3.scatter(y_test.iloc[indices], y_pred[indices], alpha=0.6, s=1)
    ax3.plot([0, 1], [0, 1], 'r--', linewidth=2, label='Perfect')
    ax3.set_xlabel('Actual Power')
    ax3.set_ylabel('Predicted Power')
    ax3.set_title('Prediction vs Actual', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Residual Distribution
    ax4 = plt.subplot(3, 4, 4)
    residuals = y_test - y_pred
    ax4.hist(residuals.iloc[indices], bins=50, alpha=0.7, edgecolor='black', density=True)
    ax4.axvline(0, color='red', linestyle='--', linewidth=2)
    ax4.axvline(np.mean(residuals), color='green', linestyle='--', linewidth=2, 
                label=f'Mean: {np.mean(residuals):.4f}')
    ax4.set_xlabel('Residuals')
    ax4.set_ylabel('Density')
    ax4.set_title('Residual Distribution', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Location Performance
    ax5 = plt.subplot(3, 4, 5)
    location_rmse = [0.0192, 0.1495, 0.1910, 0.1185]  # From previous evaluation
    location_r2 = [0.9955, 0.4850, 0.4673, 0.7251]
    locations = ['Loc 1', 'Loc 2', 'Loc 3', 'Loc 4']
    
    bars = ax5.bar(locations, location_rmse, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax5.set_title('RMSE by Location', fontweight='bold')
    ax5.set_ylabel('RMSE')
    ax5.tick_params(axis='x', rotation=45)
    ax5.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, location_rmse):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{value:.4f}', ha='center', va='bottom', fontsize=8)
    
    # 6. Location R² Performance
    ax6 = plt.subplot(3, 4, 6)
    bars = ax6.bar(locations, location_r2, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
    ax6.set_title('R² by Location', fontweight='bold')
    ax6.set_ylabel('R²')
    ax6.tick_params(axis='x', rotation=45)
    ax6.grid(True, alpha=0.3)
    
    # Add value labels
    for bar, value in zip(bars, location_r2):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{value:.4f}', ha='center', va='bottom', fontsize=8)
    
    # 7. Feature Importance (Top 10)
    ax7 = plt.subplot(3, 4, 7)
    importance = model.feature_importances_
    feature_names = X_test.columns
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False).head(10)
    
    bars = ax7.barh(range(len(importance_df)), importance_df['importance'])
    ax7.set_yticks(range(len(importance_df)))
    ax7.set_yticklabels([f.split('_')[0] for f in importance_df['feature']], fontsize=8)
    ax7.set_xlabel('Feature Importance')
    ax7.set_title('Top 10 Features', fontweight='bold')
    ax7.invert_yaxis()
    ax7.grid(True, alpha=0.3)
    
    # 8. Performance Summary Table
    ax8 = plt.subplot(3, 4, 8)
    ax8.axis('tight')
    ax8.axis('off')
    
    summary_data = [
        ['Model', 'RMSE', 'R²', 'MAE'],
        ['XGBoost', '0.1353', '0.7210', '0.0896'],
        ['LightGBM', '0.1414', '0.6955', '0.0960'],
        ['LSTM', '0.2484', '0.0605', '0.2069'],
        ['GRU', '0.2484', '0.0603', '0.2061']
    ]
    
    table = ax8.table(cellText=summary_data[1:], colLabels=summary_data[0],
                     cellLoc='center', loc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.2, 1.5)
    ax8.set_title('Performance Summary', fontsize=10, pad=10)
    
    # 9. Time Series Sample
    ax9 = plt.subplot(3, 4, 9)
    start_idx = np.random.randint(0, len(y_test) - 200)
    end_idx = start_idx + 200
    
    time_indices = range(start_idx, end_idx)
    ax9.plot(time_indices, y_test.iloc[start_idx:end_idx], label='Actual', alpha=0.8, linewidth=1)
    ax9.plot(time_indices, y_pred[start_idx:end_idx], label='Predicted', alpha=0.8, linewidth=1)
    ax9.set_xlabel('Time Index')
    ax9.set_ylabel('Power')
    ax9.set_title('Time Series Sample', fontweight='bold')
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)
    
    # 10. Error Distribution
    ax10 = plt.subplot(3, 4, 10)
    abs_errors = np.abs(residuals)
    ax10.hist(abs_errors.iloc[indices], bins=50, alpha=0.7, edgecolor='black', density=True)
    ax10.set_xlabel('Absolute Error')
    ax10.set_ylabel('Density')
    ax10.set_title('Error Distribution', fontweight='bold')
    ax10.grid(True, alpha=0.3)
    
    # 11. Residuals vs Fitted
    ax11 = plt.subplot(3, 4, 11)
    sample_indices_500 = np.random.choice(len(y_pred), 500, replace=False)
    ax11.scatter(y_pred[sample_indices_500], residuals.iloc[sample_indices_500], alpha=0.6, s=1)
    ax11.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax11.set_xlabel('Fitted Values')
    ax11.set_ylabel('Residuals')
    ax11.set_title('Residuals vs Fitted', fontweight='bold')
    ax11.grid(True, alpha=0.3)
    
    # 12. Cumulative Error Distribution
    ax12 = plt.subplot(3, 4, 12)
    sorted_errors = np.sort(abs_errors.iloc[indices])
    cumulative = np.arange(1, len(sorted_errors) + 1) / len(sorted_errors)
    
    ax12.plot(sorted_errors, cumulative, linewidth=2)
    ax12.set_xlabel('Absolute Error')
    ax12.set_ylabel('Cumulative Probability')
    ax12.set_title('Cumulative Error Distribution', fontweight='bold')
    ax12.grid(True, alpha=0.3)
    
    # Add percentile lines
    for percentile in [50, 90, 95, 99]:
        value = np.percentile(sorted_errors, percentile)
        ax12.axvline(value, color='red', linestyle='--', alpha=0.7, linewidth=1)
        ax12.text(value, 0.1, f'{percentile}%', rotation=90, fontsize=8, va='bottom')
    
    plt.suptitle('Wind Power Forecasting - Model Evaluation Dashboard', 
                 fontsize=18, fontweight='bold', y=0.98)
    
    plt.tight_layout()
    plt.savefig('comprehensive_evaluation_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create separate detailed plots for key insights
    
    # Detailed Location Analysis
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Detailed Location Analysis', fontsize=16, fontweight='bold')
    
    for i, location in enumerate([1, 2, 3, 4]):
        ax = axes[i//2, i%2]
        loc_mask = loc_test == location
        y_loc = y_test[loc_mask]
        y_pred_loc = y_pred[loc_mask]
        
        sample_size_loc = min(500, len(y_loc))
        indices_loc = np.random.choice(len(y_loc), sample_size_loc, replace=False)
        
        ax.scatter(y_loc.iloc[indices_loc], y_pred_loc[indices_loc], alpha=0.6, s=1)
        ax.plot([0, 1], [0, 1], 'r--', linewidth=2)
        ax.set_xlabel('Actual Power')
        ax.set_ylabel('Predicted Power')
        ax.set_title(f'Location {location}: RMSE={location_rmse[i]:.4f}, R²={location_r2[i]:.4f}')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('detailed_location_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Feature Importance Detailed
    plt.figure(figsize=(12, 8))
    top_20_features = importance_df.head(20)
    
    plt.barh(range(len(top_20_features)), top_20_features['importance'])
    plt.yticks(range(len(top_20_features)), 
              [f.replace('_', ' ').title() for f in top_20_features['feature']])
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Most Important Features - XGBoost', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig('detailed_feature_importance.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n✅ All evaluation visualizations generated successfully!")
    print("\n📊 Generated Files:")
    print("- comprehensive_evaluation_dashboard.png")
    print("- detailed_location_analysis.png") 
    print("- detailed_feature_importance.png")

if __name__ == "__main__":
    generate_evaluation_plots()
