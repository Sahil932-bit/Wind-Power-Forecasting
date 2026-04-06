import numpy as np
import pandas as pd
import pickle

def quick_evaluation():
    """Quick model evaluation without complex indexing"""
    print("="*60)
    print("QUICK MODEL EVALUATION")
    print("="*60)
    
    # Load models and data
    try:
        with open('trained_models.pkl', 'rb') as f:
            ml_models = pickle.load(f)
    except:
        print("❌ ML models not found")
        return
    
    try:
        with open('processed_wind_data.pkl', 'rb') as f:
            data = pickle.load(f)
    except:
        print("❌ Processed data not found")
        return
    
    X_test = data['X_test']
    y_test = data['y_test']
    loc_test = data['loc_test']
    
    print(f"📊 Test set: {len(X_test):,} samples")
    print(f"📍 Locations: {sorted(loc_test.unique())}")
    
    # Evaluate XGBoost (best model)
    if 'XGBoost' in ml_models['models']:
        model = ml_models['models']['XGBoost']
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mse = np.mean((y_test - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_test - y_pred))
        
        # R² calculation
        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        print(f"\n🏆 XGBoost Results:")
        print(f"   RMSE: {rmse:.4f}")
        print(f"   MAE:  {mae:.4f}")
        print(f"   R²:   {r2:.4f}")
        
        # Location-specific evaluation
        print(f"\n📍 Location Performance:")
        for location in sorted(loc_test.unique()):
            loc_mask = loc_test == location
            if loc_mask.sum() > 0:
                y_loc = y_test[loc_mask]
                y_pred_loc = y_pred[loc_mask]
                
                mse_loc = np.mean((y_loc - y_pred_loc) ** 2)
                rmse_loc = np.sqrt(mse_loc)
                r2_loc = 1 - (np.sum((y_loc - y_pred_loc) ** 2) / 
                             np.sum((y_loc - np.mean(y_loc)) ** 2))
                
                print(f"   Location {location}: RMSE={rmse_loc:.4f}, R²={r2_loc:.4f}")
        
        # Basic statistics
        print(f"\n📈 Prediction Statistics:")
        print(f"   Actual Power - Mean: {np.mean(y_test):.4f}, Std: {np.std(y_test):.4f}")
        print(f"   Predicted Power - Mean: {np.mean(y_pred):.4f}, Std: {np.std(y_pred):.4f}")
        
        # Error distribution
        residuals = y_test - y_pred
        print(f"   Residuals - Mean: {np.mean(residuals):.4f}, Std: {np.std(residuals):.4f}")
        
        # Save quick results
        results = {
            'model': 'XGBoost',
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'test_samples': len(y_test),
            'actual_mean': np.mean(y_test),
            'predicted_mean': np.mean(y_pred)
        }
        
        with open('quick_evaluation_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        
        print(f"\n✅ Evaluation completed!")
        print(f"💾 Results saved to: quick_evaluation_results.pkl")
        
        return results
    
    else:
        print("❌ XGBoost model not found")
        return None

if __name__ == "__main__":
    results = quick_evaluation()
