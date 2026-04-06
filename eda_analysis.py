import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class WindPowerEDA:
    def __init__(self, processed_data=None):
        self.data = processed_data
        if processed_data is None:
            self.load_data()
        
    def load_data(self):
        """Load processed data from file"""
        import pickle
        with open('processed_wind_data.pkl', 'rb') as f:
            self.data = pickle.load(f)
    
    def load_raw_data(self):
        """Load raw data for original analysis"""
        location_paths = [
            "Dataset/Location1.csv",
            "Dataset/Location2.csv", 
            "Dataset/Location3.csv",
            "Dataset/Location4.csv"
        ]
        
        dfs = []
        for i, path in enumerate(location_paths):
            df = pd.read_csv(path)
            df['location'] = i + 1
            dfs.append(df)
        
        self.raw_data = pd.concat(dfs, ignore_index=True)
        self.raw_data['Time'] = pd.to_datetime(self.raw_data['Time'])
        return self.raw_data
    
    def basic_statistics(self):
        """Generate basic statistics of the dataset"""
        print("=" * 60)
        print("BASIC DATASET STATISTICS")
        print("=" * 60)
        
        raw_data = self.load_raw_data()
        
        print(f"Total Records: {len(raw_data):,}")
        print(f"Number of Locations: {raw_data['location'].nunique()}")
        print(f"Date Range: {raw_data['Time'].min()} to {raw_data['Time'].max()}")
        print(f"Time Span: {(raw_data['Time'].max() - raw_data['Time'].min()).days} days")
        
        print("\nRecords per Location:")
        location_counts = raw_data['location'].value_counts().sort_index()
        for loc, count in location_counts.items():
            print(f"  Location {loc}: {count:,} records")
        
        print("\nTarget Variable (Power) Statistics:")
        power_stats = raw_data['Power'].describe()
        for stat, value in power_stats.items():
            print(f"  {stat.capitalize()}: {value:.4f}")
        
        print(f"\nPower Distribution:")
        zero_power = (raw_data['Power'] == 0).sum()
        print(f"  Zero Power Readings: {zero_power:,} ({zero_power/len(raw_data)*100:.1f}%)")
        print(f"  Max Power: {raw_data['Power'].max():.4f}")
        print(f"  Mean Power: {raw_data['Power'].mean():.4f}")
        
        return raw_data
    
    def visualize_power_distribution(self, raw_data):
        """Visualize power output distribution"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Wind Power Output Analysis', fontsize=16, fontweight='bold')
        
        # Overall power distribution
        axes[0, 0].hist(raw_data['Power'], bins=50, alpha=0.7, edgecolor='black')
        axes[0, 0].set_title('Power Output Distribution')
        axes[0, 0].set_xlabel('Power (Normalized)')
        axes[0, 0].set_ylabel('Frequency')
        axes[0, 0].axvline(raw_data['Power'].mean(), color='red', linestyle='--', 
                           label=f'Mean: {raw_data["Power"].mean():.3f}')
        axes[0, 0].legend()
        
        # Power by location
        for loc in sorted(raw_data['location'].unique()):
            loc_data = raw_data[raw_data['location'] == loc]
            axes[0, 1].hist(loc_data['Power'], bins=30, alpha=0.6, 
                          label=f'Location {loc}', edgecolor='black')
        axes[0, 1].set_title('Power Distribution by Location')
        axes[0, 1].set_xlabel('Power (Normalized)')
        axes[0, 1].set_ylabel('Frequency')
        axes[0, 1].legend()
        
        # Power by hour of day
        hourly_power = raw_data.groupby(raw_data['Time'].dt.hour)['Power'].mean()
        axes[1, 0].plot(hourly_power.index, hourly_power.values, marker='o', linewidth=2)
        axes[1, 0].set_title('Average Power by Hour of Day')
        axes[1, 0].set_xlabel('Hour of Day')
        axes[1, 0].set_ylabel('Average Power')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Power by month
        monthly_power = raw_data.groupby(raw_data['Time'].dt.month)['Power'].mean()
        axes[1, 1].plot(monthly_power.index, monthly_power.values, marker='o', linewidth=2)
        axes[1, 1].set_title('Average Power by Month')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_ylabel('Average Power')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('power_distribution_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def weather_analysis(self, raw_data):
        """Analyze weather variables and their relationship with power"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Weather Variables Analysis', fontsize=16, fontweight='bold')
        
        # Temperature vs Power
        axes[0, 0].scatter(raw_data['temperature_2m'], raw_data['Power'], 
                          alpha=0.3, s=1)
        axes[0, 0].set_title('Temperature vs Power')
        axes[0, 0].set_xlabel('Temperature (°F)')
        axes[0, 0].set_ylabel('Power')
        
        # Wind Speed 10m vs Power
        axes[0, 1].scatter(raw_data['windspeed_10m'], raw_data['Power'], 
                          alpha=0.3, s=1)
        axes[0, 1].set_title('Wind Speed (10m) vs Power')
        axes[0, 1].set_xlabel('Wind Speed (m/s)')
        axes[0, 1].set_ylabel('Power')
        
        # Wind Speed 100m vs Power
        axes[0, 2].scatter(raw_data['windspeed_100m'], raw_data['Power'], 
                          alpha=0.3, s=1)
        axes[0, 2].set_title('Wind Speed (100m) vs Power')
        axes[0, 2].set_xlabel('Wind Speed (m/s)')
        axes[0, 2].set_ylabel('Power')
        
        # Wind direction distribution
        wind_dir_10m = raw_data['winddirection_10m'].dropna()
        axes[1, 0].hist(wind_dir_10m, bins=36, alpha=0.7, edgecolor='black')
        axes[1, 0].set_title('Wind Direction Distribution (10m)')
        axes[1, 0].set_xlabel('Wind Direction (degrees)')
        axes[1, 0].set_ylabel('Frequency')
        
        # Humidity vs Power
        axes[1, 1].scatter(raw_data['relativehumidity_2m'], raw_data['Power'], 
                          alpha=0.3, s=1)
        axes[1, 1].set_title('Relative Humidity vs Power')
        axes[1, 1].set_xlabel('Relative Humidity (%)')
        axes[1, 1].set_ylabel('Power')
        
        # Wind gusts vs Power
        axes[1, 2].scatter(raw_data['windgusts_10m'], raw_data['Power'], 
                          alpha=0.3, s=1)
        axes[1, 2].set_title('Wind Gusts vs Power')
        axes[1, 2].set_xlabel('Wind Gusts (m/s)')
        axes[1, 2].set_ylabel('Power')
        
        plt.tight_layout()
        plt.savefig('weather_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def correlation_analysis(self, raw_data):
        """Correlation analysis between variables"""
        # Select numeric columns for correlation
        numeric_cols = ['temperature_2m', 'relativehumidity_2m', 'dewpoint_2m',
                       'windspeed_10m', 'windspeed_100m', 'winddirection_10m',
                       'winddirection_100m', 'windgusts_10m', 'Power']
        
        corr_matrix = raw_data[numeric_cols].corr()
        
        # Create correlation heatmap
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f', cbar_kws={"shrink": .8})
        plt.title('Correlation Matrix of Weather Variables and Power', 
                 fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Show correlations with Power
        power_corr = corr_matrix['Power'].sort_values(ascending=False)
        print("\nCorrelations with Power:")
        for var, corr in power_corr.items():
            if var != 'Power':
                print(f"  {var}: {corr:.3f}")
        
        return corr_matrix
    
    def time_series_analysis(self, raw_data):
        """Time series analysis of power output"""
        fig, axes = plt.subplots(3, 1, figsize=(15, 12))
        fig.suptitle('Time Series Analysis', fontsize=16, fontweight='bold')
        
        # Sample data for plotting (take first location)
        loc1_data = raw_data[raw_data['location'] == 1].head(24*7)  # First week
        
        # Power time series
        axes[0].plot(loc1_data['Time'], loc1_data['Power'], linewidth=1)
        axes[0].set_title('Power Output - First Week (Location 1)')
        axes[0].set_ylabel('Power')
        axes[0].grid(True, alpha=0.3)
        
        # Wind speed time series
        axes[1].plot(loc1_data['Time'], loc1_data['windspeed_10m'], 
                    label='10m', alpha=0.7)
        axes[1].plot(loc1_data['Time'], loc1_data['windspeed_100m'], 
                    label='100m', alpha=0.7)
        axes[1].set_title('Wind Speed Time Series')
        axes[1].set_ylabel('Wind Speed (m/s)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Temperature time series
        axes[2].plot(loc1_data['Time'], loc1_data['temperature_2m'], 
                    color='red', linewidth=1)
        axes[2].set_title('Temperature Time Series')
        axes[2].set_ylabel('Temperature (°F)')
        axes[2].set_xlabel('Time')
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('time_series_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def location_comparison(self, raw_data):
        """Compare characteristics across locations"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Location Comparison Analysis', fontsize=16, fontweight='bold')
        
        # Average power by location
        loc_power = raw_data.groupby('location')['Power'].mean()
        axes[0, 0].bar(loc_power.index, loc_power.values)
        axes[0, 0].set_title('Average Power by Location')
        axes[0, 0].set_xlabel('Location')
        axes[0, 0].set_ylabel('Average Power')
        
        # Average wind speed by location
        loc_wind_10m = raw_data.groupby('location')['windspeed_10m'].mean()
        loc_wind_100m = raw_data.groupby('location')['windspeed_100m'].mean()
        
        x = np.arange(len(loc_wind_10m))
        width = 0.35
        axes[0, 1].bar(x - width/2, loc_wind_10m.values, width, 
                      label='10m', alpha=0.7)
        axes[0, 1].bar(x + width/2, loc_wind_100m.values, width, 
                      label='100m', alpha=0.7)
        axes[0, 1].set_title('Average Wind Speed by Location')
        axes[0, 1].set_xlabel('Location')
        axes[0, 1].set_ylabel('Wind Speed (m/s)')
        axes[0, 1].set_xticks(x)
        axes[0, 1].legend()
        
        # Power variability (std) by location
        loc_power_std = raw_data.groupby('location')['Power'].std()
        axes[1, 0].bar(loc_power_std.index, loc_power_std.values)
        axes[1, 0].set_title('Power Variability (Std) by Location')
        axes[1, 0].set_xlabel('Location')
        axes[1, 0].set_ylabel('Power Std Dev')
        
        # Zero power percentage by location
        zero_power_pct = raw_data.groupby('location')['Power'].apply(
            lambda x: (x == 0).sum() / len(x) * 100)
        axes[1, 1].bar(zero_power_pct.index, zero_power_pct.values)
        axes[1, 1].set_title('Zero Power Percentage by Location')
        axes[1, 1].set_xlabel('Location')
        axes[1, 1].set_ylabel('Zero Power (%)')
        
        plt.tight_layout()
        plt.savefig('location_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def feature_importance_analysis(self):
        """Analyze feature importance from processed data"""
        if self.data is None:
            print("No processed data available")
            return
        
        X_train = self.data['X_train']
        y_train = self.data['y_train']
        
        # Calculate correlation with target for each feature
        correlations = []
        feature_names = X_train.columns
        
        for feature in feature_names:
            corr = np.corrcoef(X_train[feature], y_train)[0, 1]
            correlations.append(abs(corr))  # Use absolute value
        
        # Create DataFrame for visualization
        corr_df = pd.DataFrame({
            'Feature': feature_names,
            'Correlation': correlations
        }).sort_values('Correlation', ascending=False)
        
        # Plot top 20 features
        top_features = corr_df.head(20)
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(len(top_features)), top_features['Correlation'])
        plt.yticks(range(len(top_features)), top_features['Feature'])
        plt.xlabel('Absolute Correlation with Power')
        plt.title('Top 20 Features by Correlation with Power Output')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\nTop 15 Features by Correlation:")
        for i, row in top_features.head(15).iterrows():
            print(f"  {row['Feature']}: {row['Correlation']:.3f}")
        
        return corr_df
    
    def missing_data_analysis(self, raw_data):
        """Analyze missing data patterns"""
        print("\n" + "=" * 60)
        print("MISSING DATA ANALYSIS")
        print("=" * 60)
        
        missing_counts = raw_data.isnull().sum()
        missing_pct = (missing_counts / len(raw_data)) * 100
        
        missing_df = pd.DataFrame({
            'Missing Count': missing_counts,
            'Missing %': missing_pct
        }).sort_values('Missing Count', ascending=False)
        
        print("Missing Data Summary:")
        print(missing_df[missing_df['Missing Count'] > 0])
        
        if missing_df['Missing Count'].sum() == 0:
            print("No missing data found!")
        else:
            # Visualize missing data
            plt.figure(figsize=(10, 6))
            missing_df[missing_df['Missing Count'] > 0]['Missing %'].plot(kind='bar')
            plt.title('Missing Data Percentage by Variable')
            plt.ylabel('Missing %')
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig('missing_data.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def generate_eda_report(self):
        """Generate comprehensive EDA report"""
        print("Starting Comprehensive EDA Analysis...")
        
        # Load raw data
        raw_data = self.load_raw_data()
        
        # Basic statistics
        self.basic_statistics()
        
        # Visualizations
        print("\nGenerating visualizations...")
        self.visualize_power_distribution(raw_data)
        self.weather_analysis(raw_data)
        self.correlation_analysis(raw_data)
        self.time_series_analysis(raw_data)
        self.location_comparison(raw_data)
        self.feature_importance_analysis()
        self.missing_data_analysis(raw_data)
        
        print("\n" + "=" * 60)
        print("EDA ANALYSIS COMPLETED!")
        print("=" * 60)
        print("Generated files:")
        print("- power_distribution_analysis.png")
        print("- weather_analysis.png") 
        print("- correlation_matrix.png")
        print("- time_series_analysis.png")
        print("- location_comparison.png")
        print("- feature_importance.png")
        print("- missing_data.png")

if __name__ == "__main__":
    # Run EDA
    eda = WindPowerEDA()
    eda.generate_eda_report()
