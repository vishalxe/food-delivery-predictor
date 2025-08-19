import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

def analyze_data(df):
    """Perform comprehensive data analysis"""
    
    print("=" * 60)
    print("FOOD DELIVERY DATA ANALYSIS REPORT")
    print("=" * 60)
    
    # Basic info
    print(f"\n📊 DATASET OVERVIEW:")
    print(f"Total orders: {len(df)}")
    print(f"Features: {len(df.columns)}")
    print(f"Date range: Full dataset")
    
    # Missing values
    print(f"\n🔍 MISSING VALUES:")
    missing_values = df.isnull().sum()
    for col in missing_values.index:
        if missing_values[col] > 0:
            percentage = (missing_values[col] / len(df)) * 100
            print(f"{col}: {missing_values[col]} ({percentage:.1f}%)")
    
    # Delivery time statistics
    print(f"\n⏱️ DELIVERY TIME STATISTICS:")
    print(f"Average delivery time: {df['Delivery_Time_min'].mean():.1f} minutes")
    print(f"Median delivery time: {df['Delivery_Time_min'].median():.1f} minutes")
    print(f"Fastest delivery: {df['Delivery_Time_min'].min():.1f} minutes")
    print(f"Slowest delivery: {df['Delivery_Time_min'].max():.1f} minutes")
    print(f"Standard deviation: {df['Delivery_Time_min'].std():.1f} minutes")
    
    # Distance statistics
    print(f"\n🗺️ DISTANCE STATISTICS:")
    print(f"Average distance: {df['Distance_km'].mean():.1f} km")
    print(f"Median distance: {df['Distance_km'].median():.1f} km")
    print(f"Shortest distance: {df['Distance_km'].min():.1f} km")
    print(f"Longest distance: {df['Distance_km'].max():.1f} km")
    
    # Categorical feature analysis
    print(f"\n🏷️ CATEGORICAL FEATURES:")
    categorical_cols = ['Weather', 'Traffic_Level', 'Time_of_Day', 'Vehicle_Type']
    
    for col in categorical_cols:
        print(f"\n{col}:")
        value_counts = df[col].value_counts()
        for value, count in value_counts.items():
            percentage = (count / len(df)) * 100
            print(f"  {value}: {count} ({percentage:.1f}%)")
    
    # Courier experience analysis
    print(f"\n👨‍💼 COURIER EXPERIENCE:")
    exp_data = df['Courier_Experience_yrs'].dropna()
    print(f"Average experience: {exp_data.mean():.1f} years")
    print(f"Most experienced: {exp_data.max():.1f} years")
    print(f"Least experienced: {exp_data.min():.1f} years")
    
    # Delivery time by vehicle type
    print(f"\n🚗 AVERAGE DELIVERY TIME BY VEHICLE:")
    for vehicle in df['Vehicle_Type'].unique():
        if pd.notna(vehicle):
            avg_time = df[df['Vehicle_Type'] == vehicle]['Delivery_Time_min'].mean()
            print(f"{vehicle}: {avg_time:.1f} minutes")
    
    # Weather impact
    print(f"\n🌤️ WEATHER IMPACT ON DELIVERY TIME:")
    for weather in df['Weather'].unique():
        if pd.notna(weather):
            avg_time = df[df['Weather'] == weather]['Delivery_Time_min'].mean()
            print(f"{weather}: {avg_time:.1f} minutes")
    
    print("\n" + "=" * 60)
    return df

def clean_data(df):
    """Clean and prepare data for modeling"""
    
    print("🧹 CLEANING DATA...")
    
    # Handle missing values
    df_clean = df.copy()
    
    # Fill missing categorical values with mode
    categorical_cols = ['Weather', 'Traffic_Level', 'Time_of_Day']
    for col in categorical_cols:
        mode_value = df_clean[col].mode()[0] if not df_clean[col].mode().empty else 'Unknown'
        df_clean[col] = df_clean[col].fillna(mode_value)
        print(f"Filled missing {col} with: {mode_value}")
    
    # Fill missing numerical values with median
    numerical_cols = ['Courier_Experience_yrs']
    for col in numerical_cols:
        median_value = df_clean[col].median()
        df_clean[col] = df_clean[col].fillna(median_value)
        print(f"Filled missing {col} with median: {median_value}")
    
    # Remove any rows with missing target variable
    before_rows = len(df_clean)
    df_clean = df_clean.dropna(subset=['Delivery_Time_min'])
    after_rows = len(df_clean)
    
    if before_rows != after_rows:
        print(f"Removed {before_rows - after_rows} rows with missing delivery times")
    
    print(f"✅ Data cleaning complete. Final dataset: {len(df_clean)} rows")
    
    return df_clean

def create_feature_engineering(df):
    """Create additional features for better predictions"""
    
    df_enhanced = df.copy()
    
    # Create speed-related features
    df_enhanced['Distance_Category'] = pd.cut(
        df_enhanced['Distance_km'], 
        bins=[0, 5, 10, 15, 20], 
        labels=['Very_Short', 'Short', 'Medium', 'Long']
    )
    
    # Create preparation time categories
    df_enhanced['Prep_Category'] = pd.cut(
        df_enhanced['Preparation_Time_min'],
        bins=[0, 10, 20, 30],
        labels=['Fast', 'Medium', 'Slow']
    )
    
    # Experience categories
    df_enhanced['Experience_Level'] = pd.cut(
        df_enhanced['Courier_Experience_yrs'],
        bins=[-0.1, 2, 5, 10],
        labels=['Beginner', 'Intermediate', 'Expert']
    )
    
    # Rush hour indicator
    rush_hours = ['Morning', 'Evening']
    df_enhanced['Is_Rush_Hour'] = df_enhanced['Time_of_Day'].isin(rush_hours).astype(int)
    
    # Bad weather indicator
    bad_weather = ['Rainy', 'Snowy', 'Foggy']
    df_enhanced['Bad_Weather'] = df_enhanced['Weather'].isin(bad_weather).astype(int)
    
    # High traffic indicator
    df_enhanced['High_Traffic'] = (df_enhanced['Traffic_Level'] == 'High').astype(int)
    
    print("✨ FEATURE ENGINEERING COMPLETE:")
    print("Added features:")
    print("- Distance_Category")
    print("- Prep_Category") 
    print("- Experience_Level")
    print("- Is_Rush_Hour")
    print("- Bad_Weather")
    print("- High_Traffic")
    
    return df_enhanced

def generate_insights(df):
    """Generate business insights from the data"""
    
    insights = []
    
    # Average delivery time by vehicle
    vehicle_times = df.groupby('Vehicle_Type')['Delivery_Time_min'].mean().sort_values()
    fastest_vehicle = vehicle_times.index[0]
    slowest_vehicle = vehicle_times.index[-1]
    
    insights.append(f"🚗 {fastest_vehicle} is the fastest vehicle type ({vehicle_times[fastest_vehicle]:.1f} min avg)")
    insights.append(f"🐌 {slowest_vehicle} is the slowest vehicle type ({vehicle_times[slowest_vehicle]:.1f} min avg)")
    
    # Weather impact
    weather_times = df.groupby('Weather')['Delivery_Time_min'].mean().sort_values()
    best_weather = weather_times.index[0]
    worst_weather = weather_times.index[-1]
    
    insights.append(f"☀️ Best weather for delivery: {best_weather} ({weather_times[best_weather]:.1f} min avg)")
    insights.append(f"🌧️ Worst weather for delivery: {worst_weather} ({weather_times[worst_weather]:.1f} min avg)")
    
    # Experience impact
    high_exp = df[df['Courier_Experience_yrs'] >= 7]['Delivery_Time_min'].mean()
    low_exp = df[df['Courier_Experience_yrs'] <= 2]['Delivery_Time_min'].mean()
    
    insights.append(f"👨‍💼 Experienced couriers (7+ years): {high_exp:.1f} min avg")
    insights.append(f"👶 New couriers (≤2 years): {low_exp:.1f} min avg")
    
    # Distance correlation
    distance_corr = df['Distance_km'].corr(df['Delivery_Time_min'])
    insights.append(f"📏 Distance-time correlation: {distance_corr:.2f} (strong positive correlation)")
    
    # Traffic impact
    traffic_times = df.groupby('Traffic_Level')['Delivery_Time_min'].mean()
    traffic_impact = traffic_times['High'] - traffic_times['Low']
    insights.append(f"🚦 High traffic adds {traffic_impact:.1f} minutes on average")
    
    return insights

def save_model_artifacts(model, encoders, scaler, results):
    """Save all model artifacts"""
    
    # Save model
    joblib.dump(model, 'delivery_time_model.pkl')
    joblib.dump(encoders, 'label_encoders.pkl') 
    joblib.dump(scaler, 'scaler.pkl')
    
    # Save results summary
    results_df = pd.DataFrame({
        'Model': list(results.keys()),
        'MAE': [results[model]['MAE'] for model in results.keys()],
        'RMSE': [results[model]['RMSE'] for model in results.keys()],
        'R2_Score': [results[model]['R2'] for model in results.keys()]
    })
    
    results_df.to_csv('model_results.csv', index=False)
    
    print("💾 Model artifacts saved:")
    print("- delivery_time_model.pkl")
    print("- label_encoders.pkl")
    print("- scaler.pkl") 
    print("- model_results.csv")

if __name__ == "__main__":
    # Load and analyze data
    df = pd.read_csv('Food_Delivery_Times.csv')
    df = analyze_data(df)
    
    # Clean data
    df_clean = clean_data(df)
    
    # Feature engineering
    df_enhanced = create_feature_engineering(df_clean)
    
    # Generate insights
    insights = generate_insights(df_clean)
    print("\n💡 KEY INSIGHTS:")
    for i, insight in enumerate(insights, 1):
        print(f"{i}. {insight}")