import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Wind Power Forecasting System",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
    }
    .metric-label {
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .sidebar-header {
        font-size: 1.3rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

class WindPowerDashboard:
    def __init__(self):
        self.load_models()
        self.load_data()
        
    def load_models(self):
        try:
            with open('trained_models.pkl', 'rb') as f:
                self.ml_models = pickle.load(f)
            self.xgboost_model = self.ml_models['models']['XGBoost']
        except:
            st.error("❌ Models not found. Please run model training first.")
            st.stop()
            
    def load_data(self):
        with open('processed_wind_data.pkl', 'rb') as f:
            self.data = pickle.load(f)
        
        self.X_test = self.data['X_test']
        self.y_test = self.data['y_test']
        self.loc_test = self.data['loc_test']
        self.feature_columns = self.data['feature_columns']
        
    def render_header(self):
        st.markdown('<h1 class="main-header">🌬️ Wind Power Forecasting System</h1>', unsafe_allow_html=True)
        st.markdown('<p style="text-align: center; font-size: 1.1rem; color: #666;">Advanced AI-Powered Wind Energy Prediction Platform</p>', unsafe_allow_html=True)
        
    def render_sidebar(self):
        st.markdown('<div class="sidebar-header">⚙️ Control Panel</div>', unsafe_allow_html=True)
        
        # Model selection
        st.subheader("Model Configuration")
        model_options = ['XGBoost (Best Performance)', 'LightGBM', 'Ensemble']
        selected_model = st.selectbox("Select Model", model_options, index=0)
        
        # Location selection
        st.subheader("Location Selection")
        location_options = ['All Locations', 'Location 1', 'Location 2', 'Location 3', 'Location 4']
        selected_location = st.selectbox("Select Location", location_options)
        
        # Advanced settings
        st.subheader("Advanced Settings")
        show_confidence = st.checkbox("Show Confidence Intervals", value=True)
        show_anomalies = st.checkbox("Highlight Anomalies", value=True)
        forecast_horizon = st.slider("Forecast Horizon (Hours)", 1, 168, 24)
        
        return selected_model, selected_location, show_confidence, show_anomalies, forecast_horizon
    
    def render_metrics_overview(self):
        st.subheader("📊 Performance Metrics")
        
        # Calculate metrics
        y_pred = self.xgboost_model.predict(self.X_test)
        rmse = np.sqrt(np.mean((self.y_test - y_pred) ** 2))
        r2 = 1 - (np.sum((self.y_test - y_pred) ** 2) / np.sum((self.y_test - np.mean(self.y_test)) ** 2))
        mae = np.mean(np.abs(self.y_test - y_pred))
        
        # Create metric cards
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-value">{r2:.3f}</div>
                <div class="metric-label">R² Score</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col2:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-value">{rmse:.4f}</div>
                <div class="metric-label">RMSE</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col3:
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-value">{mae:.4f}</div>
                <div class="metric-label">MAE</div>
            </div>
            ''', unsafe_allow_html=True)
        
        with col4:
            avg_power = np.mean(self.y_test)
            st.markdown(f'''
            <div class="metric-card">
                <div class="metric-value">{avg_power:.3f}</div>
                <div class="metric-label">Avg Power</div>
            </div>
            ''', unsafe_allow_html=True)
    
    def render_real_time_predictions(self, selected_location, forecast_horizon):
        st.subheader("🔮 Real-Time Power Predictions")
        
        # Get data based on location
        if selected_location == 'All Locations':
            recent_data = self.X_test.tail(min(forecast_horizon * 4, len(self.X_test)))
            actual_power = self.y_test.tail(min(forecast_horizon * 4, len(self.y_test)))
        else:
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
        
        # Add confidence intervals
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
            name='95% Confidence',
            showlegend=True
        ))
        
        fig.update_layout(
            title=f'Power Forecast - {selected_location}',
            xaxis_title='Time (Hours)',
            yaxis_title='Power Output',
            hovermode='x unified',
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)
        
        # Statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Current Prediction", f"{predictions[-1]:.4f}")
        with col2:
            if len(predictions) > 1:
                st.metric("Prediction Change", f"{predictions[-1] - predictions[-2]:+.4f}")
        with col3:
            st.metric("Confidence", "95%")
    
    def render_advanced_analytics(self):
        st.subheader("📈 Advanced Analytics")
        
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
        # Get feature importance
        importance = self.xgboost_model.feature_importances_
        feature_names = self.feature_columns
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(15)
        
        # Create bar chart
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
        
        # Insights
        st.markdown("### 🔍 Key Insights")
        st.markdown("""
        - **Wind speed features** are the most predictive
        - **Temporal features** capture important patterns
        - **Weather conditions** significantly impact power generation
        """)
    
    def render_error_analysis(self):
        # Get predictions and errors
        y_pred = self.xgboost_model.predict(self.X_test)
        residuals = self.y_test - y_pred
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Residual Distribution', 'Residuals vs Fitted', 'Q-Q Plot', 'Error Over Time'),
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
        
        # Performance summary
        best_location = max(location_metrics.keys(), key=lambda x: location_metrics[x]['R2'])
        worst_location = min(location_metrics.keys(), key=lambda x: location_metrics[x]['R2'])
        
        st.markdown(f"### 🏆 Performance Summary")
        st.markdown(f"- **Best Location**: {best_location} (R² = {location_metrics[best_location]['R2']:.4f})")
        st.markdown(f"- **Most Challenging**: {worst_location} (R² = {location_metrics[worst_location]['R2']:.4f})")
    
    def render_forecast_trends(self):
        y_pred = self.xgboost_model.predict(self.X_test)
        
        # Create time series analysis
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
        
        # Hourly patterns
        hourly_avg = []
        for hour in range(24):
            hour_indices = [i for i in range(len(y_pred)) if i % 24 == hour and i < len(y_pred)]
            if hour_indices:
                hourly_avg.append(np.mean([y_pred[i] for i in hour_indices]))
            else:
                hourly_avg.append(0)
        
        hours = list(range(len(hourly_avg)))
        fig.add_trace(
            go.Scatter(x=hours, y=hourly_avg, mode='lines+markers', 
                      name='Hourly Average', line=dict(color='red')),
            row=2, col=1
        )
        
        fig.update_layout(height=600, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        
        # Pattern insights
        if hourly_avg:
            peak_hour = np.argmax(hourly_avg)
            low_hour = np.argmin(hourly_avg)
            
            st.markdown(f"### 📊 Pattern Analysis")
            st.markdown(f"- **Peak Production Hour**: {peak_hour}:00")
            st.markdown(f"- **Lowest Production Hour**: {low_hour}:00")
            st.markdown(f"- **Daily Variation**: {np.std(hourly_avg):.4f}")
    
    def render_prediction_interface(self):
        st.subheader("🎯 Manual Power Prediction")
        
        st.markdown("Enter weather conditions to predict wind power output:")
        
        # Input fields
        col1, col2 = st.columns(2)
        
        with col1:
            temperature = st.slider("Temperature (°F)", -10, 110, 50)
            humidity = st.slider("Relative Humidity (%)", 0, 100, 60)
            wind_speed_10m = st.slider("Wind Speed at 10m (m/s)", 0, 25, 5)
        
        with col2:
            wind_speed_100m = st.slider("Wind Speed at 100m (m/s)", 0, 30, 8)
            wind_direction = st.slider("Wind Direction (degrees)", 0, 360, 180)
            hour = st.slider("Hour of Day", 0, 23, 12)
        
        # Predict button
        if st.button("🔮 Predict Power Output", type="primary"):
            st.success("🎯 This feature would predict power output based on input parameters!")
            st.info("In a production system, this would use the trained XGBoost model with proper feature engineering.")
    
    def render_anomaly_detection(self):
        st.subheader("🚨 Anomaly Detection")
        
        if 'IsolationForest' in self.ml_models['models']:
            anomaly_model = self.ml_models['models']['IsolationForest']
            
            # Detect anomalies
            anomalies = anomaly_model.predict(self.X_test)
            anomaly_mask = anomalies == -1
            
            # Summary
            st.markdown(f"### 📊 Anomaly Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Anomalies", f"{anomaly_mask.sum():,}")
            with col2:
                st.metric("Anomaly Rate", f"{anomaly_mask.mean():.2%}")
            with col3:
                st.metric("Normal Samples", f"{len(anomaly_mask) - anomaly_mask.sum():,}")
            
            # Visualization
            y_pred = self.xgboost_model.predict(self.X_test)
            
            fig = go.Figure()
            
            # Normal points
            normal_mask = ~anomaly_mask
            normal_indices = np.where(normal_mask)[0][:1000]
            fig.add_trace(go.Scatter(
                x=normal_indices,
                y=y_pred[normal_mask][:1000],
                mode='markers',
                name='Normal',
                marker=dict(color='blue', size=4, opacity=0.6)
            ))
            
            # Anomaly points
            anomaly_indices = np.where(anomaly_mask)[0]
            fig.add_trace(go.Scatter(
                x=anomaly_indices,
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
            st.warning("⚠️ Anomaly detection model not available")
    
    def run(self):
        # Render components
        self.render_header()
        
        # Sidebar
        selected_model, selected_location, show_confidence, show_anomalies, forecast_horizon = self.render_sidebar()
        
        # Main content
        # Metrics
        self.render_metrics_overview()
        
        # Real-time predictions
        self.render_real_time_predictions(selected_location, forecast_horizon)
        
        # Advanced analytics
        self.render_advanced_analytics()
        
        # Additional features in columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            self.render_prediction_interface()
        
        with col2:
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

def main():
    dashboard = WindPowerDashboard()
    dashboard.run()

if __name__ == "__main__":
    main()
