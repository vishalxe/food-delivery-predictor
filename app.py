import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
import matplotlib.pyplot as plt
from delivery_model import DeliveryTimePredictor
import joblib
import warnings
warnings.filterwarnings('ignore')
from sklearn.preprocessing import LabelEncoder

# Page configuration
st.set_page_config(
    page_title="🚚 Food Delivery Time Predictor",
    page_icon="🚚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #FF6B35;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4A90E2;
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
    .prediction-box {
        background: linear-gradient(135deg, #FF6B35 0%, #F7931E 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
    }
    .sidebar-info {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'predictor' not in st.session_state:
    st.session_state.predictor = None

def load_data():
    """Load the delivery data"""
    try:
        df = pd.read_csv('Food_Delivery_Times.csv')
        return df
    except FileNotFoundError:
        st.error("❌ Please make sure Food_Delivery_Times.csv is in the project directory")
        return None

def create_eda_plots(df):
    """Create exploratory data analysis plots"""
    
    # Distribution of delivery times
    fig1 = px.histogram(
        df, x='Delivery_Time_min', 
        title='📊 Distribution of Delivery Times',
        nbins=30,
        color_discrete_sequence=['#FF6B35']
    )
    fig1.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    # Delivery time by weather
    fig2 = px.box(
        df, x='Weather', y='Delivery_Time_min',
        title='🌤️ Delivery Time by Weather Conditions',
        color='Weather'
    )
    fig2.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    # Distance vs Delivery time scatter
    df_plot = df.copy()
    if 'Courier_Experience_yrs' in df_plot.columns:
        df_plot['Courier_Experience_yrs'] = df_plot['Courier_Experience_yrs'].fillna(1)
    fig3 = px.scatter(
        df_plot, x='Distance_km', y='Delivery_Time_min',
        color='Vehicle_Type', size='Courier_Experience_yrs',
        title='🛵 Distance vs Delivery Time by Vehicle Type',
        hover_data=['Weather', 'Traffic_Level']
    )
    fig3.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    # Traffic impact
    fig4 = px.violin(
        df, x='Traffic_Level', y='Delivery_Time_min',
        title='🚦 Traffic Level Impact on Delivery Time',
        color='Traffic_Level'
    )
    fig4.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig1, fig2, fig3, fig4

def create_model_performance_plots(results):
    """Create model performance comparison plots"""
    
    # Extract metrics
    models = list(results.keys())
    mae_scores = [results[model]['MAE'] for model in models]
    r2_scores = [results[model]['R2'] for model in models]
    rmse_scores = [results[model]['RMSE'] for model in models]
    
    # Create subplot
    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=('Mean Absolute Error', 'R² Score', 'Root Mean Square Error'),
        specs=[[{"secondary_y": False}, {"secondary_y": False}, {"secondary_y": False}]]
    )
    
    # MAE
    fig.add_trace(
        go.Bar(x=models, y=mae_scores, name='MAE', marker_color='#FF6B35'),
        row=1, col=1
    )
    
    # R²
    fig.add_trace(
        go.Bar(x=models, y=r2_scores, name='R²', marker_color='#4A90E2'),
        row=1, col=2
    )
    
    # RMSE
    fig.add_trace(
        go.Bar(x=models, y=rmse_scores, name='RMSE', marker_color='#50C878'),
        row=1, col=3
    )
    
    fig.update_layout(
        title_text="🎯 Model Performance Comparison",
        showlegend=False,
        height=400
    )
    
    return fig

def main():
    # Header
    st.markdown('<h1 class="main-header">🚚 Food Delivery Time Predictor</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Delivery Time Estimation System</p>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown("## 🎛️ Control Panel")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Data overview in sidebar
    st.sidebar.markdown("### 📈 Dataset Overview")
    st.sidebar.markdown(f"**Total Orders:** {len(df)}")
    st.sidebar.markdown(f"**Average Delivery Time:** {df['Delivery_Time_min'].mean():.1f} min")
    st.sidebar.markdown(f"**Distance Range:** {df['Distance_km'].min():.1f} - {df['Distance_km'].max():.1f} km")
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Analysis", "🤖 Model Training", "🔮 Predictions", "📈 Performance"])
    
    with tab1:
        st.markdown('<h2 class="sub-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            avg_time = df['Delivery_Time_min'].mean()
            st.markdown(f"""
            <div class="metric-card">
                <h3>{avg_time:.1f} min</h3>
                <p>Average Delivery Time</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            max_distance = df['Distance_km'].max()
            st.markdown(f"""
            <div class="metric-card">
                <h3>{max_distance:.1f} km</h3>
                <p>Maximum Distance</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            total_orders = len(df)
            st.markdown(f"""
            <div class="metric-card">
                <h3>{total_orders}</h3>
                <p>Total Orders</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col4:
            vehicles = df['Vehicle_Type'].nunique()
            st.markdown(f"""
            <div class="metric-card">
                <h3>{vehicles}</h3>
                <p>Vehicle Types</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Create plots
        fig1, fig2, fig3, fig4 = create_eda_plots(df)
        
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(fig1, use_container_width=True)
            st.plotly_chart(fig3, use_container_width=True)
        
        with col2:
            st.plotly_chart(fig2, use_container_width=True)
            st.plotly_chart(fig4, use_container_width=True)
        
        # Correlation heatmap
        st.markdown("### 🔥 Feature Correlation Heatmap")
        
        # Prepare data for correlation
        df_corr = df.copy()
        categorical_cols = ['Weather', 'Traffic_Level', 'Time_of_Day', 'Vehicle_Type']
        
        for col in categorical_cols:
            le = LabelEncoder()
            df_corr[col] = le.fit_transform(df_corr[col].fillna('Unknown'))
        
        # Select numeric columns for correlation
        numeric_cols = ['Distance_km', 'Weather', 'Traffic_Level', 'Time_of_Day', 
                       'Vehicle_Type', 'Preparation_Time_min', 'Courier_Experience_yrs', 'Delivery_Time_min']
        corr_matrix = df_corr[numeric_cols].corr()
        
        fig_heatmap = px.imshow(
            corr_matrix,
            title="Feature Correlation Matrix",
            color_continuous_scale='RdBu_r',
            aspect="auto"
        )
        st.plotly_chart(fig_heatmap, use_container_width=True)
    
    with tab2:
        st.markdown('<h2 class="sub-header">Model Training & Comparison</h2>', unsafe_allow_html=True)
        
        if st.button("🚀 Train Models", type="primary"):
            with st.spinner("Training models... Please wait"):
                predictor = DeliveryTimePredictor()
                results, X_test, y_test, df_processed = predictor.train_model('Food_Delivery_Times.csv')
                
                st.session_state.model_trained = True
                st.session_state.predictor = predictor
                st.session_state.results = results
                
                st.success("✅ Models trained successfully!")
                
                # Display performance comparison
                performance_fig = create_model_performance_plots(results)
                st.plotly_chart(performance_fig, use_container_width=True)
                
                # Best model info
                best_model = min(results.keys(), key=lambda x: results[x]['MAE'])
                best_mae = results[best_model]['MAE']
                
                st.markdown(f"""
                <div class="prediction-box">
                    <h2>🏆 Best Model: {best_model}</h2>
                    <h3>Mean Absolute Error: {best_mae:.2f} minutes</h3>
                    <p>This model has been saved and is ready for predictions!</p>
                </div>
                """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown('<h2 class="sub-header">Make Delivery Time Predictions</h2>', unsafe_allow_html=True)
        
        if not st.session_state.model_trained:
            st.warning("⚠️ Please train the model first in the 'Model Training' tab")
        else:
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### 📋 Order Details")
                
                distance = st.slider("Distance (km)", 0.5, 20.0, 10.0, 0.1)
                weather = st.selectbox("Weather", ['Clear', 'Rainy', 'Foggy', 'Snowy', 'Windy'])
                traffic = st.selectbox("Traffic Level", ['Low', 'Medium', 'High'])
                time_of_day = st.selectbox("Time of Day", ['Morning', 'Afternoon', 'Evening', 'Night'])
                vehicle = st.selectbox("Vehicle Type", ['Bike', 'Scooter', 'Car'])
                prep_time = st.slider("Preparation Time (min)", 5, 30, 15)
                experience = st.slider("Courier Experience (years)", 0.0, 10.0, 5.0, 0.5)
            
            with col2:
                st.markdown("### 🎯 Prediction")
                
                if st.button("🔮 Predict Delivery Time", type="primary"):
                    input_data = {
                        'Distance_km': distance,
                        'Weather': weather,
                        'Traffic_Level': traffic,
                        'Time_of_Day': time_of_day,
                        'Vehicle_Type': vehicle,
                        'Preparation_Time_min': prep_time,
                        'Courier_Experience_yrs': experience
                    }
                    
                    try:
                        predicted_time = st.session_state.predictor.predict(input_data)
                        
                        st.markdown(f"""
                        <div class="prediction-box">
                            <h2>⏱️ Estimated Delivery Time</h2>
                            <h1>{predicted_time:.1f} minutes</h1>
                            <p>≈ {predicted_time/60:.1f} hours</p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        # Additional insights
                        st.markdown("### 📋 Order Summary")
                        st.markdown(f"""
                        - **Distance**: {distance} km
                        - **Weather**: {weather}
                        - **Traffic**: {traffic}
                        - **Time**: {time_of_day}
                        - **Vehicle**: {vehicle}
                        - **Prep Time**: {prep_time} min
                        - **Courier Experience**: {experience} years
                        """)
                        
                        # Delivery time categories
                        if predicted_time <= 30:
                            category = "🟢 Very Fast"
                            color = "#28a745"
                        elif predicted_time <= 60:
                            category = "🟡 Normal"
                            color = "#ffc107"
                        elif predicted_time <= 90:
                            category = "🟠 Slow"
                            color = "#fd7e14"
                        else:
                            category = "🔴 Very Slow"
                            color = "#dc3545"
                        
                        st.markdown(f"""
                        <div style="background: {color}; color: white; padding: 1rem; border-radius: 10px; text-align: center; margin: 1rem 0;">
                            <h3>{category}</h3>
                        </div>
                        """, unsafe_allow_html=True)
                        
                    except Exception as e:
                        st.error(f"Error making prediction: {str(e)}")
    
    with tab4:
        st.markdown('<h2 class="sub-header">Model Performance & Insights</h2>', unsafe_allow_html=True)
        
        if st.session_state.model_trained:
            results = st.session_state.results
            
            # Performance metrics table
            st.markdown("### 📊 Model Comparison")
            
            metrics_df = pd.DataFrame({
                'Model': list(results.keys()),
                'MAE (minutes)': [results[model]['MAE'] for model in results.keys()],
                'RMSE (minutes)': [results[model]['RMSE'] for model in results.keys()],
                'R² Score': [results[model]['R2'] for model in results.keys()]
            })
            
            st.dataframe(
                metrics_df.style.highlight_min(subset=['MAE (minutes)', 'RMSE (minutes)'])
                                .highlight_max(subset=['R² Score'])
                                .format({'MAE (minutes)': '{:.2f}', 'RMSE (minutes)': '{:.2f}', 'R² Score': '{:.3f}'}),
                use_container_width=True
            )
            
            # Feature importance (if Random Forest is available)
            if 'Random Forest' in results:
                st.markdown("### 🎯 Feature Importance")
                
                rf_model = results['Random Forest']['model']
                if hasattr(rf_model, 'feature_importances_'):
                    feature_names = ['Distance', 'Weather', 'Traffic', 'Time of Day', 
                                   'Vehicle Type', 'Prep Time', 'Experience']
                    importance_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Importance': rf_model.feature_importances_
                    }).sort_values('Importance', ascending=True)
                    
                    fig_importance = px.bar(
                        importance_df, x='Importance', y='Feature',
                        orientation='h',
                        title='Feature Importance (Random Forest)',
                        color='Importance',
                        color_continuous_scale='Viridis'
                    )
                    fig_importance.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                    )
                    st.plotly_chart(fig_importance, use_container_width=True)
            
            # Business insights
            st.markdown("### 💡 Key Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("""
                **🎯 Model Performance:**
                - Random Forest typically performs best for this type of problem
                - Distance is usually the most important factor
                - Weather and traffic significantly impact delivery times
                """)
            
            with col2:
                st.markdown("""
                **📈 Business Recommendations:**
                - Deploy more experienced couriers during peak hours
                - Consider weather-based delivery fee adjustments
                - Optimize vehicle assignment based on distance and conditions
                """)
        
        else:
            st.info("👆 Please train the model first to see performance metrics")
    
    # Sidebar additional info
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔧 Model Features")
    st.sidebar.markdown("""
    - **Distance**: Delivery distance in km
    - **Weather**: Current weather conditions
    - **Traffic**: Traffic congestion level
    - **Time**: Time of day for delivery
    - **Vehicle**: Type of delivery vehicle
    - **Prep Time**: Food preparation time
    - **Experience**: Courier experience in years
    """)
    
    st.sidebar.markdown("### 📚 About")
    st.sidebar.markdown("""
    This app uses machine learning to predict food delivery times based on various factors. 
    The model is trained on historical delivery data and can help optimize delivery operations.
    """)

if __name__ == "__main__":
    main()