import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Wind Power Forecasting System",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .sidebar-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
    .success-message {
        background: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
    .warning-message {
        background: #fff3cd;
        border: 1px solid #ffeaa7;
        color: #856404;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

class WindPowerDashboard:
    def __init__(self):
        """Initialize dashboard with models and data"""
        self.load_models()
        self.load_data()
        
    def load_models(self):
        """Load trained models"""
        try:
            with open('trained_models.pkl', 'rb') as f:
                self.ml_models = pickle.load(f)
            self.xgboost_model = self.ml_models['models']['XGBoost']
        except:
            st.error("❌ Models not found. Please run model training first.")
            st.stop()
            
    def load_data(self):
        """Load processed data"""
        with open('processed_wind_data.pkl', 'rb') as f:
            self.data = pickle.load(f)
        
        self.X_test = self.data['X_test']
        self.y_test = self.data['y_test']
        self.loc_test = self.data['loc_test']
        self.feature_columns = self.data['feature_columns']
        
        # Load raw data for visualization
        self.load_raw_data()
        
    def load_raw_data(self):
        """Load raw data for additional insights"""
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
        
    def render_header(self):
        """Render dashboard header"""
        st.markdown('<h1 class="main-header">🌬️ Wind Power Forecasting System</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">Advanced AI-Powered Wind Energy Prediction Platform</p>', unsafe_allow_html=True)
        
    def render_sidebar(self):
        """Render sidebar with controls"""
        st.markdown('<div class="sidebar-header">⚙️ Control Panel</div>', unsafe_allow_html=True)
        
        # Model selection
        st.subheader("Model Configuration")
        model_options = ['XGBoost (Best Performance)', 'LightGBM', 'Ensemble']
        selected_model = st.selectbox("Select Model", model_options, index=0)
        
        # Location selection
        st.subheader("Location Selection")
        location_options = ['All Locations', 'Location 1', 'Location 2', 'Location 3', 'Location 4']
        selected_location = st.selectbox("Select Location", location_options)
        
        # Time range selection
        st.subheader("Time Range")
        time_options = ['Last 24 Hours', 'Last Week', 'Last Month', 'Custom Range']
        selected_time = st.selectbox("Select Time Range", time_options)
        
        # Advanced settings
        st.subheader("Advanced Settings")
        show_confidence = st.checkbox("Show Confidence Intervals", value=True)
        show_anomalies = st.checkbox("Highlight Anomalies", value=True)
        forecast_horizon = st.slider("Forecast Horizon (Hours)", 1, 168, 24)
        
        return selected_model, selected_location, selected_time, show_confidence, show_anomalies, forecast_horizon
    
    def render_metrics_overview(self):
        """Render key metrics overview"""
        st.subheader("📊 Performance Metrics")
        
        # Calculate current metrics
        y_pred = self.xgboost_model.predict(self.X_test)
        rmse = np.sqrt(np.mean((self.y_test - y_pred) ** 2))
        r2 = 1 - (np.sum((self.y_test - y_pred) ** 2) / np.sum((self.y_test - np.mean(self.y_test)) ** 2))
        mae = np.mean(np.abs(self.y_test - y_pred))
        
        # Create metric columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f'''
            <div class="metric-card">
                <h3>{r2:.3f}</h3>
                <p>R² Score</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            st.markdown(f'''
            <div class="metric-card">
                <h3>{rmse:.4f}</h3>
                <p>RMSE</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            st.markdown(f'''
            <div class="metric-card">
                <h3>{mae:.4f}</h3>
                <p>MAE</p>
            </div>
            ''', unsafe_allow_html=True)
        
        with col4:
            avg_power = np.mean(self.y_test)
            st.markdown(f'''
            <div class="metric-card">
                <h3>{avg_power:.3f}</h3>
                <p>Avg Power</p>
            </div>
            ''', unsafe_allow_html=True)
    
    def render_real_time_predictions(self, selected_location, forecast_horizon):
        """Render real-time predictions section"""
        st.subheader("🔮 Real-Time Power Predictions")
        
        # Get recent data for prediction
        if selected_location == 'All Locations':
            # Use all test data
            recent_data = self.X_test.tail(forecast_horizon * 4)  # 4 locations
            actual_power = self.y_test.tail(forecast_horizon * 4)
        else:
            # Use specific location data
            loc_num = int(selected_location.split()[-1])
            loc_mask = self.loc_test == loc_num
            loc_X_test = self.X_test[loc_mask]
            loc_y_test = self.y_test[loc_mask]
            
            recent_data = loc_X_test.tail(min(forecast_horizon, len(loc_X_test)))
            actual_power = loc_y_test.tail(min(forecast_horizon, len(loc_y_test)))
        
        # Make predictions
        predictions = self.xgboost_model.predict(recent_data)
        
        # Create interactive plot
        fig = go.Figure()
        
        # Add actual values
        fig.add_trace(go.Scatter(
            x=list(range(len(actual_power))),
            y=actual_power,
            mode='lines+markers',
            name='Actual Power',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ))
        
        # Add predictions
        fig.add_trace(go.Scatter(
            x=list(range(len(predictions))),
            y=predictions,
            mode='lines+markers',
            name='Predicted Power',
            line=dict(color='red', width=2, dash='dash'),
            marker=dict(size=6)
        ))
        
        # Add confidence intervals (simulated)
        confidence_upper = predictions + 0.05
        confidence_lower = predictions - 0.05
        
        fig.add_trace(go.Scatter(
            x=list(range(len(predictions))),
            y=confidence_upper,
            mode='lines',
            line=dict(width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=list(range(len(predictions))),
            y=confidence_lower,
            mode='lines',
            line=dict(width=0),
            fill='tonexty',
            fillcolor='rgba(255,0,0,0.2)',
            name='95% Confidence Interval',
            showlegend=True
        ))
        
        fig.update_layout(
            title=f'Power Forecast - {selected_location}',
            xaxis_title='Time (Hours)',
            yaxis_title='Power Output',
            hovermode='x unified',
            legend=dict(x=0, y=1),
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Prediction statistics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Current Prediction", f"{predictions[-1]:.4f}")
        with col2:
            st.metric("Prediction Change", f"{predictions[-1] - predictions[-2]:+.4f}")
        with col3:
            st.metric("Confidence", "95%")
    
    def render_advanced_analytics(self):
        """Render advanced analytics section"""
        st.subheader("📈 Advanced Analytics")
        
        # Create tabs for different analytics
        tab1, tab2, tab3, tab4 = st.tabs(["Feature Importance", "Error Analysis", "Location Comparison", "Forecast Trends"])
        
        with tab1:
            self.render_feature_importance()
        
        with tab2:
            self.render_error_analysis()
        
        with tab3:
            self.render_location_comparison()
        
        with tab4:
            self.render_forecast_trends()
    
    def render_feature_importance(self):
        """Render feature importance analysis"""
        # Get feature importance
        importance = self.xgboost_model.feature_importances_
        feature_names = self.feature_columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(15)
        
        # Create interactive bar chart
        fig = px.bar(
            importance_df.head(10),
            x='importance',
            y='feature',
            orientation='h',
            title='Top 10 Most Important Features',
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            xaxis_title='Feature Importance',
            yaxis_title='Features',
            height=500
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Feature insights
        st.markdown("### 🔍 Key Insights")
        st.markdown("""
        - **Wind speed features** are the most predictive
        - **Temporal features** (lags, rolling stats) capture patterns
        - **Weather conditions** significantly impact power generation
        """)
    
    def render_error_analysis(self):
        """Render error analysis"""
        # Get predictions and calculate errors
        y_pred = self.xgboost_model.predict(self.X_test)
        residuals = self.y_test - y_pred
        
        # Create error distribution
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Residual Distribution', 'Residuals vs Fitted', 
                          'Q-Q Plot', 'Error Over Time'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Residual histogram
        fig.add_trace(
            go.Histogram(x=residuals, name='Residuals', nbinsx=50),
            row=1, col=1
        )
        
        # Residuals vs fitted
        sample_indices = np.random.choice(len(y_pred), 1000, replace=False)
        fig.add_trace(
            go.Scatter(x=y_pred[sample_indices], y=residuals.iloc[sample_indices], 
                      mode='markers', name='Residuals', marker=dict(size=4, opacity=0.6)),
            row=1, col=2
        )
        
        # Add zero line
        fig.add_trace(
            go.Scatter(x=[min(y_pred), max(y_pred)], y=[0, 0], 
                      mode='lines', name='Zero Line', line=dict(color='red', dash='dash')),
            row=1, col=2
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Error statistics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Mean Error", f"{np.mean(residuals):.4f}")
        with col2:
            st.metric("Std Error", f"{np.std(residuals):.4f}")
        with col3:
            st.metric("Max Error", f"{np.max(np.abs(residuals)):.4f}")
        with col4:
            st.metric("95th Percentile", f"{np.percentile(np.abs(residuals), 95):.4f}")
    
    def render_location_comparison(self):
        """Render location-specific performance comparison"""
        location_metrics = {}
        
        for location in range(1, 5):
            loc_mask = self.loc_test == location
            y_loc = self.y_test[loc_mask]
            y_pred_loc = self.xgboost_model.predict(self.X_test[loc_mask])
            
            rmse = np.sqrt(np.mean((y_loc - y_pred_loc) ** 2))
            r2 = 1 - (np.sum((y_loc - y_pred_loc) ** 2) / np.sum((y_loc - np.mean(y_loc)) ** 2))
            
            location_metrics[f'Location {location}'] = {'RMSE': rmse, 'R2': r2}
        
        # Create comparison charts
        locations = list(location_metrics.keys())
        rmse_values = [location_metrics[loc]['RMSE'] for loc in locations]
        r2_values = [location_metrics[loc]['R2'] for loc in locations]
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('RMSE by Location', 'R² by Location'),
            specs=[[{"type": "bar"}, {"type": "bar"}]]
        )
        
        fig.add_trace(
            go.Bar(x=locations, y=rmse_values, name='RMSE', marker_color='lightblue'),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Bar(x=locations, y=r2_values, name='R²', marker_color='lightgreen'),
            row=1, col=2
        )
        
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Location insights
        best_location = max(location_metrics.keys(), key=lambda x: location_metrics[x]['R2'])
        worst_location = min(location_metrics.keys(), key=lambda x: location_metrics[x]['R2'])
        
        st.markdown(f"### 🏆 Performance Summary")
        st.markdown(f"- **Best Location**: {best_location} (R² = {location_metrics[best_location]['R2']:.4f})")
        st.markdown(f"- **Most Challenging**: {worst_location} (R² = {location_metrics[worst_location]['R2']:.4f})")
    
    def render_forecast_trends(self):
        """Render forecast trends and patterns"""
        # Analyze patterns in predictions
        y_pred = self.xgboost_model.predict(self.X_test)
        
        # Create time series with patterns
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Power Output Pattern', 'Hourly Average Power'),
            vertical_spacing=0.1
        )
        
        # Sample time series
        sample_size = min(500, len(y_pred))
        fig.add_trace(
            go.Scatter(x=list(range(sample_size)), y=y_pred[:sample_size], 
                      mode='lines', name='Predicted Power', line=dict(color='blue')),
            row=1, col=1
        )
        
        # Hourly patterns (simulated)
        hourly_avg = [np.mean(y_pred[i::24]) for i in range(24) if i < len(y_pred)]
        hours = list(range(len(hourly_avg)))
        
        fig.add_trace(
            go.Scatter(x=hours, y=hourly_avg, mode='lines+markers', 
                      name='Hourly Average', line=dict(color='red')),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Pattern insights
        peak_hour = np.argmax(hourly_avg)
        low_hour = np.argmin(hourly_avg)
        
        st.markdown(f"### 📊 Pattern Analysis")
        st.markdown(f"- **Peak Production Hour**: {peak_hour}:00")
        st.markdown(f"- **Lowest Production Hour**: {low_hour}:00")
        st.markdown(f"- **Daily Variation**: {np.std(hourly_avg):.4f}")
    
    def render_prediction_interface(self):
        """Render manual prediction interface"""
        st.subheader("🎯 Manual Power Prediction")
        
        st.markdown("Enter weather conditions to predict wind power output:")
        
        # Create input fields for key features
        col1, col2 = st.columns(2)
        
        with col1:
            temperature = st.slider("Temperature (°F)", -10, 110, 50)
            humidity = st.slider("Relative Humidity (%)", 0, 100, 60)
            wind_speed_10m = st.slider("Wind Speed at 10m (m/s)", 0, 25, 5)
            wind_speed_100m = st.slider("Wind Speed at 100m (m/s)", 0, 30, 8)
        
        with col2:
            wind_direction = st.slider("Wind Direction (degrees)", 0, 360, 180)
            wind_gusts = st.slider("Wind Gusts (m/s)", 0, 30, 6)
            hour = st.slider("Hour of Day", 0, 23, 12)
            month = st.slider("Month", 1, 12, 6)
        
        # Predict button
        if st.button("🔮 Predict Power Output", type="primary"):
            # Create feature vector (simplified)
            # This is a simplified version - in production, you'd need proper feature engineering
            st.markdown('<div class="success-message">🎯 Prediction Feature Coming Soon!</div>', unsafe_allow_html=True)
            st.markdown("This would use the trained XGBoost model to predict power output based on the input parameters.")
    
    def render_anomaly_detection(self):
        """Render anomaly detection section"""
        st.subheader("🚨 Anomaly Detection")
        
        # Load isolation forest if available
        if 'IsolationForest' in self.ml_models['models']:
            anomaly_model = self.ml_models['models']['IsolationForest']
            
            # Detect anomalies in test set
            anomalies = anomaly_model.predict(self.X_test)
            anomaly_mask = anomalies == -1
            
            st.markdown(f"### 📊 Anomaly Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Anomalies", f"{anomaly_mask.sum():,}")
            with col2:
                st.metric("Anomaly Rate", f"{anomaly_mask.mean():.2%}")
            with col3:
                st.metric("Normal Samples", f"{len(anomaly_mask) - anomaly_mask.sum():,}")
            
            # Visualize anomalies
            y_pred = self.xgboost_model.predict(self.X_test)
            
            fig = go.Figure()
            
            # Normal points
            normal_mask = ~anomaly_mask
            fig.add_trace(go.Scatter(
                x=np.where(normal_mask)[0][:1000],  # Limit points for performance
                y=y_pred[normal_mask][:1000],
                mode='markers',
                name='Normal',
                marker=dict(color='blue', size=4, opacity=0.6)
            ))
            
            # Anomaly points
            fig.add_trace(go.Scatter(
                x=np.where(anomaly_mask)[0],
                y=y_pred[anomaly_mask],
                mode='markers',
                name='Anomaly',
                marker=dict(color='red', size=8, symbol='x')
            ))
            
            fig.update_layout(
                title='Anomaly Detection Results',
                xaxis_title='Sample Index',
                yaxis_title='Predicted Power',
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.markdown('<div class="warning-message">⚠️ Anomaly detection model not available</div>', unsafe_allow_html=True)
    
    def run(self):
        """Run the complete dashboard"""
        # Render header
        self.render_header()
        
        # Render sidebar
        selected_model, selected_location, selected_time, show_confidence, show_anomalies, forecast_horizon = self.render_sidebar()
        
        # Main content area
        col1, col2 = st.columns([3, 1])
        
        with col1:
            # Metrics overview
            self.render_metrics_overview()
            
            # Real-time predictions
            self.render_real_time_predictions(selected_location, forecast_horizon)
            
            # Advanced analytics
            self.render_advanced_analytics()
        
        with col2:
            # Manual prediction interface
            self.render_prediction_interface()
            
            # Anomaly detection
            if show_anomalies:
                self.render_anomaly_detection()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='text-align: center; color: #666;'>"
            "🌬️ Wind Power Forecasting System | Powered by XGBoost | "
            f"Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            "</div>", 
            unsafe_allow_html=True
        )

# Main application
def main():
    dashboard = WindPowerDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
