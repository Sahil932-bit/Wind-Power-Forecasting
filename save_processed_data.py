import pickle
import json
from data_preprocessing import WindPowerDataPreprocessor

def save_processed_data(processed_data, filename="processed_wind_data.pkl"):
    """Save processed data to file"""
    with open(filename, 'wb') as f:
        pickle.dump(processed_data, f)
    print(f"Processed data saved to {filename}")

def load_processed_data(filename="processed_wind_data.pkl"):
    """Load processed data from file"""
    with open(filename, 'rb') as f:
        return pickle.load(f)

def save_feature_info(processed_data, filename="feature_info.json"):
    """Save feature information for reference"""
    info = {
        'feature_columns': processed_data['feature_columns'],
        'n_features': len(processed_data['feature_columns']),
        'train_samples': len(processed_data['X_train']),
        'val_samples': len(processed_data['X_val']),
        'test_samples': len(processed_data['X_test']),
        'locations': {
            'train': processed_data['loc_train'].unique().tolist(),
            'val': processed_data['loc_val'].unique().tolist(),
            'test': processed_data['loc_test'].unique().tolist()
        }
    }
    
    with open(filename, 'w') as f:
        json.dump(info, f, indent=2)
    print(f"Feature information saved to {filename}")

if __name__ == "__main__":
    # Run preprocessing and save results
    preprocessor = WindPowerDataPreprocessor()
    
    location_paths = [
        "Dataset/Location1.csv",
        "Dataset/Location2.csv", 
        "Dataset/Location3.csv",
        "Dataset/Location4.csv"
    ]
    
    processed_data = preprocessor.preprocess_pipeline(location_paths)
    
    # Save processed data
    save_processed_data(processed_data)
    save_feature_info(processed_data)
    
    print("\nData preprocessing and saving completed!")
    print("Files created:")
    print("- processed_wind_data.pkl (processed data)")
    print("- feature_info.json (feature information)")
