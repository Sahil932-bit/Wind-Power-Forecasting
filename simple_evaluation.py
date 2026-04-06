import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def evaluate_models():
    """Simple model evaluation focusing on key metrics"""
    print("="*80)
    print("SIMPLE MODEL EVALUATION")
    print("="*80)
    
    # Load models and data
    with open('trained_models.pkl', 'rb') as f:
        ml_models = pickle.load(f)
    
    with open('deep_learning_models.pkl', 'rb') as f:
        dl_models = pickle.load(f)
    
    with open('processed_wind_data.pkl', 'rb') as f:
        data = pickle.load(f)
    
    X_test = data['X_test']
    y_test = data['y_test']
    loc_test = data['loc_test']
    
    print(f"Test set size: {len(X_test):,} samples")
    
    # Evaluate ML models
    print("\n📊 Machine Learning Models:")
    ml_results = {}
    
    for model_name in ['XGBoost', 'LightGBM']:
        if model_name in ml_models['models']:
            model = ml_models['models'][model_name]
            y_pred = model.predict(X_test)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            ml_results[model_name] = {
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'predictions': y_pred
            }
            
            print(f"  {model_name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
    
    # Evaluate DL models (simplified)
    print("\n🧠 Deep Learning Models:")
    dl_results = {}
    
    # Prepare sequences for DL models
    sequence_length = 24
    sequences_X = []
    sequences_y = []
    
    for location in range(1, 5):
        loc_mask = loc_test == location
        X_loc = X_test[loc_mask].values
        y_loc = y_test[loc_mask].values
        
        for i in range(sequence_length, len(X_loc)):
            sequences_X.append(X_loc[i-sequence_length:i])
            sequences_y.append(y_loc[i])
    
    X_test_seq = np.array(sequences_X)
    y_test_seq = np.array(sequences_y)
    
    for model_name in ['LSTM', 'GRU']:
        if model_name in dl_models['models']:
            model = dl_models['models'][model_name]
            y_pred = model.predict(X_test_seq).flatten()
            
            rmse = np.sqrt(mean_squared_error(y_test_seq, y_pred))
            mae = mean_absolute_error(y_test_seq, y_pred)
            r2 = r2_score(y_test_seq, y_pred)
            
            dl_results[model_name] = {
                'RMSE': rmse,
                'MAE': mae,
                'R2': r2,
                'predictions': y_pred
            }
            
            print(f"  {model_name}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}")
    
    # Combine results
    all_results = {**ml_results, **dl_results}
    
    # Create comparison table
    print("\n" + "="*60)
    print("🏆 PERFORMANCE COMPARISON")
    print("="*60)
    
    comparison_data = []
    for model_name, metrics in all_results.items():
        comparison_data.append({
            'Model': model_name,
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE'],
            'R²': metrics['R2']
        })
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values('RMSE')
    
    print(df.to_string(index=False, float_format='%.4f'))
    
    # Find best model
    best_model = df.iloc[0]['Model']
    best_rmse = df.iloc[0]['RMSE']
    best_r2 = df.iloc[0]['R²']
    
    print(f"\n🥇 Best Model: {best_model}")
    print(f"   RMSE: {best_rmse:.4f}")
    print(f"   R²: {best_r2:.4f}")
    
    # Location-specific evaluation for best model
    print(f"\n📍 Location-Specific Performance ({best_model}):")
    
    if best_model in ml_results:
        model = ml_models['models'][best_model]
        y_pred_all = ml_results[best_model]['predictions']
        
        for location in range(1, 5):
            loc_mask = loc_test == location
            y_loc = y_test[loc_mask]
            y_pred_loc = y_pred_all[loc_mask]
            
            rmse = np.sqrt(mean_squared_error(y_loc, y_pred_loc))
            r2 = r2_score(y_loc, y_pred_loc)
            
            print(f"  Location {location}: RMSE={rmse:.4f}, R²={r2:.4f}")
    
    # Generate simple plots
    print("\n📊 Generating evaluation plots...")
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Model Evaluation Summary', fontsize=16, fontweight='bold')
    
    # Plot 1: RMSE Comparison
    models = list(all_results.keys())
    rmse_values = [all_results[m]['RMSE'] for m in models]
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    axes[0, 0].bar(models, rmse_values, color=colors[:len(models)])
    axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
    axes[0, 0].set_ylabel('RMSE')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    # Plot 2: R² Comparison
    r2_values = [all_results[m]['R2'] for m in models]
    axes[0, 1].bar(models, r2_values, color=colors[:len(models)])
    axes[0, 1].set_title('R² Comparison (Higher is Better)')
    axes[0, 1].set_ylabel('R²')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    # Plot 3: Prediction vs Actual (Best Model)
    if best_model in ml_results:
        y_true = y_test
        y_pred = ml_results[best_model]['predictions']
        
        # Sample for visualization
        sample_size = min(1000, len(y_true))
        indices = np.random.choice(len(y_true), sample_size, replace=False)
        
        axes[1, 0].scatter(y_true[indices], y_pred[indices], alpha=0.5, s=1)
        axes[1, 0].plot([0, 1], [0, 1], 'r--', linewidth=2)
        axes[1, 0].set_title(f'Prediction vs Actual ({best_model})')
        axes[1, 0].set_xlabel('Actual Power')
        axes[1, 0].set_ylabel('Predicted Power')
    
    # Plot 4: Residual Distribution
    if best_model in ml_results:
        residuals = y_true - y_pred
        axes[1, 1].hist(residuals[indices], bins=50, alpha=0.7, edgecolor='black')
        axes[1, 1].set_title(f'Residual Distribution ({best_model})')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].axvline(0, color='red', linestyle='--', linewidth=2)
    
    plt.tight_layout()
    plt.savefig('simple_evaluation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save results
    results_summary = {
        'comparison_table': df,
        'best_model': best_model,
        'all_results': all_results,
        'evaluation_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open('simple_evaluation_results.pkl', 'wb') as f:
        pickle.dump(results_summary, f)
    
    print(f"\n✅ Evaluation completed!")
    print(f"📊 Plots saved to: simple_evaluation.png")
    print(f"💾 Results saved to: simple_evaluation_results.pkl")
    
    return results_summary

if __name__ == "__main__":
    results = evaluate_models()
