import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class DeliveryTimePredictor:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_and_preprocess_data(self, file_path):
        """Load and preprocess the delivery data"""
        # Load data
        df = pd.read_csv(file_path)
        
        # Handle missing values
        df['Weather'] = df['Weather'].fillna('Clear')
        df['Traffic_Level'] = df['Traffic_Level'].fillna('Medium')
        df['Time_of_Day'] = df['Time_of_Day'].fillna('Afternoon')
        df['Courier_Experience_yrs'] = df['Courier_Experience_yrs'].fillna(df['Courier_Experience_yrs'].median())
        
        # Remove rows with missing delivery time (target variable)
        df = df.dropna(subset=['Delivery_Time_min'])
        
        return df
    
    def encode_features(self, df, fit=True):
        """Encode categorical features"""
        categorical_features = ['Weather', 'Traffic_Level', 'Time_of_Day', 'Vehicle_Type']
        
        df_encoded = df.copy()
        
        for feature in categorical_features:
            if fit:
                le = LabelEncoder()
                df_encoded[feature] = le.fit_transform(df_encoded[feature])
                self.label_encoders[feature] = le
            else:
                if feature in self.label_encoders:
                    # Handle unknown categories
                    known_categories = set(self.label_encoders[feature].classes_)
                    df_encoded[feature] = df_encoded[feature].apply(
                        lambda x: x if x in known_categories else self.label_encoders[feature].classes_[0]
                    )
                    df_encoded[feature] = self.label_encoders[feature].transform(df_encoded[feature])
        
        return df_encoded
    
    def prepare_features(self, df):
        """Prepare features for training"""
        # Select features (excluding Order_ID and target variable)
        feature_columns = ['Distance_km', 'Weather', 'Traffic_Level', 'Time_of_Day', 
                          'Vehicle_Type', 'Preparation_Time_min', 'Courier_Experience_yrs']
        
        X = df[feature_columns]
        y = df['Delivery_Time_min']
        
        self.feature_columns = feature_columns
        
        return X, y
    
    def train_model(self, file_path):
        """Train the delivery time prediction model"""
        # Load and preprocess data
        df = self.load_and_preprocess_data(file_path)
        
        # Encode categorical features
        df_encoded = self.encode_features(df, fit=True)
        
        # Prepare features
        X, y = self.prepare_features(df_encoded)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train multiple models and select the best one
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression()
        }
        
        best_model = None
        best_score = float('inf')
        model_results = {}
        
        for name, model in models.items():
            if name == 'Linear Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            model_results[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': np.sqrt(mse),
                'R2': r2,
                'model': model
            }
            
            if mae < best_score:
                best_score = mae
                best_model = model
                self.model = model
        
        # Save the best model
        joblib.dump(self.model, 'delivery_time_model.pkl')
        joblib.dump(self.label_encoders, 'label_encoders.pkl')
        joblib.dump(self.scaler, 'scaler.pkl')
        
        return model_results, X_test, y_test, df
    
    def predict(self, input_data):
        """Make prediction for new data"""
        if self.model is None:
            # Load saved model
            self.model = joblib.load('delivery_time_model.pkl')
            self.label_encoders = joblib.load('label_encoders.pkl')
            self.scaler = joblib.load('scaler.pkl')
        
        # Encode input data
        input_df = pd.DataFrame([input_data])
        input_encoded = self.encode_features(input_df, fit=False)
        
        # Scale if using Linear Regression
        if isinstance(self.model, LinearRegression):
            input_scaled = self.scaler.transform(input_encoded[self.feature_columns])
            prediction = self.model.predict(input_scaled)
        else:
            prediction = self.model.predict(input_encoded[self.feature_columns])
        
        return prediction[0]

if __name__ == "__main__":
    # Initialize predictor
    predictor = DeliveryTimePredictor()
    
    # Train model
    print("Training delivery time prediction model...")
    results, X_test, y_test, df = predictor.train_model('Food_Delivery_Times.csv')
    
    # Display results
    print("\nModel Performance Comparison:")
    print("-" * 60)
    for model_name, metrics in results.items():
        print(f"{model_name}:")
        print(f"  MAE: {metrics['MAE']:.2f} minutes")
        print(f"  RMSE: {metrics['RMSE']:.2f} minutes")
        print(f"  R² Score: {metrics['R2']:.3f}")
        print()
    
    # Example prediction
    sample_input = {
        'Distance_km': 10.5,
        'Weather': 'Clear',
        'Traffic_Level': 'Medium',
        'Time_of_Day': 'Evening',
        'Vehicle_Type': 'Scooter',
        'Preparation_Time_min': 15,
        'Courier_Experience_yrs': 5.0
    }
    
    predicted_time = predictor.predict(sample_input)
    print(f"Example Prediction:")
    print(f"For a {sample_input['Distance_km']}km delivery with {sample_input['Weather']} weather,")
    print(f"estimated delivery time: {predicted_time:.1f} minutes")