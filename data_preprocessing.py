import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class WindPowerDataPreprocessor:
    def __init__(self):
        self.scalers = {}
        self.feature_columns = []
        
    def load_data(self, location_paths):
        """Load data from multiple location files"""
        dfs = []
        for i, path in enumerate(location_paths):
            df = pd.read_csv(path)
            df['location'] = i + 1
            dfs.append(df)
        
        combined_df = pd.concat(dfs, ignore_index=True)
        combined_df['Time'] = pd.to_datetime(combined_df['Time'])
        combined_df = combined_df.sort_values(['location', 'Time']).reset_index(drop=True)
        
        return combined_df
    
    def transform_wind_direction(self, df):
        """Transform wind direction from degrees to sin/cos components"""
        # Convert to radians
        wind_dir_10m_rad = np.radians(df['winddirection_10m'])
        wind_dir_100m_rad = np.radians(df['winddirection_100m'])
        
        # Create sin/cos components
        df['winddirection_10m_sin'] = np.sin(wind_dir_10m_rad)
        df['winddirection_10m_cos'] = np.cos(wind_dir_10m_rad)
        df['winddirection_100m_sin'] = np.sin(wind_dir_100m_rad)
        df['winddirection_100m_cos'] = np.cos(wind_dir_100m_rad)
        
        # Drop original direction columns
        df = df.drop(['winddirection_10m', 'winddirection_100m'], axis=1)
        
        return df
    
    def create_time_features(self, df):
        """Create time-based features"""
        df['hour'] = df['Time'].dt.hour
        df['day_of_year'] = df['Time'].dt.dayofyear
        df['month'] = df['Time'].dt.month
        df['quarter'] = df['Time'].dt.quarter
        df['day_of_week'] = df['Time'].dt.dayofweek
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # Cyclical encoding for time features
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
        df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)
        
        return df
    
    def create_wind_features(self, df):
        """Create wind-related features"""
        # Wind shear between 10m and 100m
        df['wind_shear'] = df['windspeed_100m'] / (df['windspeed_10m'] + 0.001)  # Avoid division by zero
        
        # Wind speed ratio
        df['wind_speed_ratio'] = df['windspeed_100m'] / (df['windspeed_10m'] + 0.001)
        
        # Wind power potential (proportional to wind speed cubed)
        df['wind_power_potential_10m'] = df['windspeed_10m'] ** 3
        df['wind_power_potential_100m'] = df['windspeed_100m'] ** 3
        
        # Turbulence intensity
        df['turbulence_intensity_10m'] = df['windgusts_10m'] / (df['windspeed_10m'] + 0.001)
        
        return df
    
    def create_lag_features(self, df, lag_hours=[1, 2, 3, 6, 12, 24]):
        """Create lag features for time series"""
        for location in df['location'].unique():
            loc_mask = df['location'] == location
            loc_data = df[loc_mask].copy()
            
            for lag in lag_hours:
                loc_data[f'power_lag_{lag}h'] = loc_data['Power'].shift(lag)
                loc_data[f'windspeed_10m_lag_{lag}h'] = loc_data['windspeed_10m'].shift(lag)
                loc_data[f'temperature_lag_{lag}h'] = loc_data['temperature_2m'].shift(lag)
            
            df.loc[loc_mask, loc_data.columns.difference(df.columns)] = loc_data.loc[:, loc_data.columns.difference(df.columns)]
        
        return df
    
    def create_rolling_features(self, df, windows=[3, 6, 12, 24]):
        """Create rolling window features"""
        for location in df['location'].unique():
            loc_mask = df['location'] == location
            loc_data = df[loc_mask].copy()
            
            for window in windows:
                # Rolling statistics for power
                loc_data[f'power_rolling_mean_{window}h'] = loc_data['Power'].rolling(window=window).mean()
                loc_data[f'power_rolling_std_{window}h'] = loc_data['Power'].rolling(window=window).std()
                loc_data[f'power_rolling_max_{window}h'] = loc_data['Power'].rolling(window=window).max()
                loc_data[f'power_rolling_min_{window}h'] = loc_data['Power'].rolling(window=window).min()
                
                # Rolling statistics for wind speed
                loc_data[f'windspeed_10m_rolling_mean_{window}h'] = loc_data['windspeed_10m'].rolling(window=window).mean()
                loc_data[f'windspeed_10m_rolling_std_{window}h'] = loc_data['windspeed_10m'].rolling(window=window).std()
            
            df.loc[loc_mask, loc_data.columns.difference(df.columns)] = loc_data.loc[:, loc_data.columns.difference(df.columns)]
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values"""
        # Forward fill for time series data
        df = df.groupby('location').apply(lambda x: x.fillna(method='ffill')).reset_index(drop=True)
        
        # Backward fill for any remaining NaN values
        df = df.groupby('location').apply(lambda x: x.fillna(method='bfill')).reset_index(drop=True)
        
        # Fill remaining NaN values with median
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
        
        return df
    
    def split_data(self, df, test_size=0.2, val_size=0.2, random_state=42):
        """Split data into train (60%), validation (20%), and test (20%) sets"""
        # Separate features and target
        feature_cols = [col for col in df.columns if col not in ['Time', 'Power', 'location']]
        self.feature_columns = feature_cols
        
        X = df[feature_cols]
        y = df['Power']
        locations = df['location']
        
        # First split: separate test set
        X_temp, X_test, y_temp, y_test, loc_temp, loc_test = train_test_split(
            X, y, locations, test_size=test_size, random_state=random_state, stratify=locations
        )
        
        # Second split: separate train and validation from remaining data
        val_size_adjusted = val_size / (1 - test_size)  # Adjust for the remaining data
        X_train, X_val, y_train, y_val, loc_train, loc_val = train_test_split(
            X_temp, y_temp, loc_temp, test_size=val_size_adjusted, random_state=random_state, stratify=loc_temp
        )
        
        print(f"Data split completed:")
        print(f"Training set: {len(X_train)} samples ({len(X_train)/len(df)*100:.1f}%)")
        print(f"Validation set: {len(X_val)} samples ({len(X_val)/len(df)*100:.1f}%)")
        print(f"Test set: {len(X_test)} samples ({len(X_test)/len(df)*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test, loc_train, loc_val, loc_test
    
    def scale_features(self, X_train, X_val, X_test):
        """Scale features using StandardScaler"""
        scaler = StandardScaler()
        
        # Fit on training data
        X_train_scaled = scaler.fit_transform(X_train)
        
        # Transform validation and test data
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Store scaler for later use
        self.scalers['standard'] = scaler
        
        # Convert back to DataFrames with column names
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=self.feature_columns, index=X_train.index)
        X_val_scaled = pd.DataFrame(X_val_scaled, columns=self.feature_columns, index=X_val.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=self.feature_columns, index=X_test.index)
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def preprocess_pipeline(self, location_paths):
        """Complete preprocessing pipeline"""
        print("Starting data preprocessing...")
        
        # Load data
        print("Loading data...")
        df = self.load_data(location_paths)
        print(f"Loaded {len(df)} records from {len(location_paths)} locations")
        
        # Apply transformations
        print("Transforming wind directions...")
        df = self.transform_wind_direction(df)
        
        print("Creating time features...")
        df = self.create_time_features(df)
        
        print("Creating wind features...")
        df = self.create_wind_features(df)
        
        print("Creating lag features...")
        df = self.create_lag_features(df)
        
        print("Creating rolling features...")
        df = self.create_rolling_features(df)
        
        print("Handling missing values...")
        df = self.handle_missing_values(df)
        
        # Remove rows with NaN values that might be created by lag/rolling features
        df = df.dropna()
        print(f"After preprocessing: {len(df)} records, {len(df.columns)} features")
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test, loc_train, loc_val, loc_test = self.split_data(df)
        
        # Scale features
        X_train_scaled, X_val_scaled, X_test_scaled = self.scale_features(X_train, X_val, X_test)
        
        print("Preprocessing completed successfully!")
        
        return {
            'X_train': X_train_scaled, 'X_val': X_val_scaled, 'X_test': X_test_scaled,
            'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
            'loc_train': loc_train, 'loc_val': loc_val, 'loc_test': loc_test,
            'feature_columns': self.feature_columns,
            'scalers': self.scalers
        }

# Usage example
if __name__ == "__main__":
    # Initialize preprocessor
    preprocessor = WindPowerDataPreprocessor()
    
    # Define file paths
    location_paths = [
        "Dataset/Location1.csv",
        "Dataset/Location2.csv", 
        "Dataset/Location3.csv",
        "Dataset/Location4.csv"
    ]
    
    # Run preprocessing pipeline
    processed_data = preprocessor.preprocess_pipeline(location_paths)
    
    print("\nPreprocessing completed. Data ready for model training!")
