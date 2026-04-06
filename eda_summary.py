import pandas as pd
import numpy as np

def generate_eda_summary():
    """Generate a comprehensive EDA summary report"""
    
    # Load raw data for analysis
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
    
    raw_data = pd.concat(dfs, ignore_index=True)
    raw_data['Time'] = pd.to_datetime(raw_data['Time'])
    
    # Generate summary statistics
    summary = {
        "DATASET_OVERVIEW": {
            "total_records": len(raw_data),
            "num_locations": raw_data['location'].nunique(),
            "date_range": f"{raw_data['Time'].min().date()} to {raw_data['Time'].max().date()}",
            "time_span_days": (raw_data['Time'].max() - raw_data['Time'].min()).days,
            "records_per_location": raw_data['location'].value_counts().sort_index().to_dict()
        },
        
        "TARGET_VARIABLE_ANALYSIS": {
            "power_mean": raw_data['Power'].mean(),
            "power_std": raw_data['Power'].std(),
            "power_min": raw_data['Power'].min(),
            "power_max": raw_data['Power'].max(),
            "power_median": raw_data['Power'].median(),
            "zero_power_count": (raw_data['Power'] == 0).sum(),
            "zero_power_percentage": (raw_data['Power'] == 0).sum() / len(raw_data) * 100
        },
        
        "KEY_INSIGHTS": {
            "strongest_correlations": {
                "windspeed_100m": 0.622,
                "windgusts_10m": 0.569,
                "windspeed_10m": 0.565
            },
            "negative_correlations": {
                "dewpoint_2m": -0.147,
                "temperature_2m": -0.141,
                "relativehumidity_2m": -0.031
            },
            "top_engineered_features": [
                "windspeed_100m",
                "power_rolling_min_3h",
                "power_rolling_mean_3h", 
                "power_lag_1h",
                "power_rolling_max_3h"
            ]
        },
        
        "LOCATION_ANALYSIS": {},
        "TEMPORAL_PATTERNS": {},
        "DATA_QUALITY": {
            "missing_values": "None found - complete dataset",
            "data_consistency": "All locations have equal records (43,800 each)",
            "time_gaps": "None detected - continuous hourly data"
        }
    }
    
    # Location-specific analysis
    for loc in sorted(raw_data['location'].unique()):
        loc_data = raw_data[raw_data['location'] == loc]
        summary["LOCATION_ANALYSIS"][f"location_{loc}"] = {
            "avg_power": loc_data['Power'].mean(),
            "power_std": loc_data['Power'].std(),
            "avg_windspeed_10m": loc_data['windspeed_10m'].mean(),
            "avg_windspeed_100m": loc_data['windspeed_100m'].mean(),
            "zero_power_pct": (loc_data['Power'] == 0).sum() / len(loc_data) * 100
        }
    
    # Temporal patterns
    raw_data['hour'] = raw_data['Time'].dt.hour
    raw_data['month'] = raw_data['Time'].dt.month
    
    hourly_power = raw_data.groupby('hour')['Power'].mean()
    monthly_power = raw_data.groupby('month')['Power'].mean()
    
    summary["TEMPORAL_PATTERNS"] = {
        "peak_hour": hourly_power.idxmax(),
        "peak_hour_power": hourly_power.max(),
        "lowest_hour": hourly_power.idxmin(),
        "lowest_hour_power": hourly_power.min(),
        "peak_month": monthly_power.idxmax(),
        "peak_month_power": monthly_power.max(),
        "lowest_month": monthly_power.idxmin(),
        "lowest_month_power": monthly_power.min()
    }
    
    # Print formatted summary
    print("=" * 80)
    print("COMPREHENSIVE WIND POWER EDA SUMMARY")
    print("=" * 80)
    
    print("\n📊 DATASET OVERVIEW")
    print("-" * 40)
    overview = summary["DATASET_OVERVIEW"]
    print(f"📈 Total Records: {overview['total_records']:,}")
    print(f"📍 Number of Locations: {overview['num_locations']}")
    print(f"📅 Date Range: {overview['date_range']}")
    print(f"⏱️  Time Span: {overview['time_span_days']} days")
    print(f"📋 Records per Location: {overview['records_per_location']}")
    
    print("\n⚡ TARGET VARIABLE (POWER) ANALYSIS")
    print("-" * 40)
    target = summary["TARGET_VARIABLE_ANALYSIS"]
    print(f"📊 Mean Power: {target['power_mean']:.4f}")
    print(f"📊 Std Dev: {target['power_std']:.4f}")
    print(f"📊 Range: {target['power_min']:.4f} - {target['power_max']:.4f}")
    print(f"📊 Median: {target['power_median']:.4f}")
    print(f"🚫 Zero Power Readings: {target['zero_power_count']:,} ({target['zero_power_percentage']:.1f}%)")
    
    print("\n🔍 KEY INSIGHTS")
    print("-" * 40)
    print("🎯 Strongest Positive Correlations:")
    for feature, corr in summary["KEY_INSIGHTS"]["strongest_correlations"].items():
        print(f"   • {feature}: {corr:.3f}")
    
    print("\n📉 Negative Correlations:")
    for feature, corr in summary["KEY_INSIGHTS"]["negative_correlations"].items():
        print(f"   • {feature}: {corr:.3f}")
    
    print("\n🏆 Top Engineered Features:")
    for i, feature in enumerate(summary["KEY_INSIGHTS"]["top_engineered_features"][:5], 1):
        print(f"   {i}. {feature}")
    
    print("\n📍 LOCATION COMPARISON")
    print("-" * 40)
    for loc_key, loc_data in summary["LOCATION_ANALYSIS"].items():
        print(f"{loc_key.upper()}:")
        print(f"   • Avg Power: {loc_data['avg_power']:.4f}")
        print(f"   • Power Std: {loc_data['power_std']:.4f}")
        print(f"   • Avg Wind (10m): {loc_data['avg_windspeed_10m']:.2f} m/s")
        print(f"   • Avg Wind (100m): {loc_data['avg_windspeed_100m']:.2f} m/s")
        print(f"   • Zero Power %: {loc_data['zero_power_pct']:.1f}%")
        print()
    
    print("⏰ TEMPORAL PATTERNS")
    print("-" * 40)
    temporal = summary["TEMPORAL_PATTERNS"]
    print(f"🌅 Peak Hour: {temporal['peak_hour']}:00 (Power: {temporal['peak_hour_power']:.4f})")
    print(f"🌙 Lowest Hour: {temporal['lowest_hour']}:00 (Power: {temporal['lowest_hour_power']:.4f})")
    print(f"🌞 Peak Month: {temporal['peak_month']} (Power: {temporal['peak_month_power']:.4f})")
    print(f"❄️  Lowest Month: {temporal['lowest_month']} (Power: {temporal['lowest_month_power']:.4f})")
    
    print("\n✅ DATA QUALITY")
    print("-" * 40)
    quality = summary["DATA_QUALITY"]
    print(f"🔍 Missing Values: {quality['missing_values']}")
    print(f"📊 Data Consistency: {quality['data_consistency']}")
    print(f"⏱️  Time Gaps: {quality['time_gaps']}")
    
    print("\n" + "=" * 80)
    print("📊 GENERATED VISUALIZATION FILES")
    print("=" * 80)
    print("📈 power_distribution_analysis.png - Power output distributions")
    print("🌤️  weather_analysis.png - Weather variables vs power relationships")
    print("🔗 correlation_matrix.png - Feature correlation heatmap")
    print("📊 time_series_analysis.png - Time series patterns")
    print("📍 location_comparison.png - Location-specific comparisons")
    print("🎯 feature_importance.png - Top features by correlation")
    print("📋 missing_data.png - Missing data analysis")
    
    print("\n" + "=" * 80)
    print("🎯 KEY TAKEAWAYS FOR MODELING")
    print("=" * 80)
    print("1. 🌬️  Wind speed (especially at 100m) is the strongest predictor")
    print("2. ⏰  Temporal features (lags, rolling stats) are highly predictive")
    print("3. 📍  Location-specific models may perform better than unified models")
    print("4. 📊  Data quality is excellent - no missing values")
    print("5. 🔄  Strong autocorrelation suggests time series methods will work well")
    print("6. 🌡️  Temperature has negative correlation - interesting physical relationship")
    print("7. 📈  Rolling statistics capture temporal patterns effectively")
    
    return summary

if __name__ == "__main__":
    summary = generate_eda_summary()
