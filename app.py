# ================================================================
# FlySmart AI - Flight Price Prediction API (Render Deployment)
# ================================================================

# ✅ Import Libraries
import os
import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# Helper Functions (same as training)
# ================================================================

def get_season(month):
    if month in [12, 1, 2]:
        return 'Winter'
    elif month in [3, 4, 5]:
        return 'Spring'
    elif month in [6, 7, 8]:
        return 'Summer'
    else:
        return 'Fall'

def time_to_minutes(time_str):
    if pd.isna(time_str):
        return 0
    try:
        hours, minutes = map(int, str(time_str).split(':'))
        return hours * 60 + minutes
    except:
        return 0

# ================================================================
# Load Dataset and Models
# ================================================================

print("📊 Loading dataset and models...")

DATA_PATH = os.path.join(os.path.dirname(__file__), 'flight_prices_sar.csv')
MODEL_INFO_PATH = os.path.join(os.path.dirname(__file__), 'model_info.pkl')
DL_MODEL_PATH = os.path.join(os.path.dirname(__file__), 'enhanced_flight_price_model.h5')

available_airlines, available_cities = [], []
model, model_info, preprocessor = None, None, None

try:
    df = pd.read_csv(DATA_PATH)
    df_clean = df.copy()
    df_clean['date'] = pd.to_datetime(df_clean['date'])
    available_airlines = sorted(df_clean['airline'].unique())
    available_cities = sorted(df_clean['origin'].unique())
    print(f"✅ Dataset loaded: {df.shape}")
    print(f"📊 Airlines: {len(available_airlines)}, Cities: {len(available_cities)}")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    df_clean = pd.DataFrame()

# ================================================================
# Load Models
# ================================================================

print("🤖 Loading trained models...")

try:
    model_info = joblib.load(MODEL_INFO_PATH)
    print("✅ Model info loaded successfully!")

    if model_info['best_model_name'] == 'Deep Learning':
        try:
            from tensorflow.keras.models import load_model
            model = load_model(DL_MODEL_PATH)
            print("✅ Deep Learning model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading DL model: {e}")
            model = model_info.get('best_model')
            print("✅ Fallback to Random Forest model")
    else:
        model = model_info['best_model']
        print(f"✅ {model_info['best_model_name']} model loaded successfully!")

    if 'preprocessor' in model_info:
        preprocessor = model_info['preprocessor']
        print("✅ Preprocessor loaded successfully!")

except Exception as e:
    print(f"❌ Model load error: {e}")

# ================================================================
# Statistical Fallback Model
# ================================================================

if model is None:
    print("🔄 Creating statistical fallback model...")

    class StatisticalModel:
        def __init__(self, df_clean):
            self.df_clean = df_clean
            self.airline_route_stats = df_clean.groupby(['airline', 'origin', 'destination']).agg({
                'price_sar': 'mean',
                'duration_hours': 'mean',
                'stops': lambda x: x.mode()[0] if len(x.mode()) > 0 else 0
            }).reset_index()

        def predict(self, features):
            try:
                airline = features['airline'].iloc[0]
                origin = features['origin'].iloc[0]
                destination = features['destination'].iloc[0]

                stats = self.airline_route_stats[
                    (self.airline_route_stats['airline'] == airline) &
                    (self.airline_route_stats['origin'] == origin) &
                    (self.airline_route_stats['destination'] == destination)
                ]

                if len(stats) > 0:
                    base_price = stats['price_sar'].values[0]
                else:
                    base_price = self.df_clean['price_sar'].mean()

                if features['is_weekend'].iloc[0]:
                    base_price *= 1.1  # 10% weekend increase

                return np.array([[base_price]])

            except Exception:
                return np.array([[self.df_clean['price_sar'].mean()]])

    model = StatisticalModel(df_clean)
    print("✅ Statistical fallback model created!")

# ================================================================
# Flask App Setup
# ================================================================

app = Flask(__name__)
CORS(app)

# ================================================================
# API ROUTES
# ================================================================

@app.route('/')
def home():
    """Root endpoint with documentation"""
    return jsonify({
        'message': 'FlySmart AI Flight Price Prediction API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Predict prices for all airlines',
            '/predict_cheapest': 'POST - Get cheapest airline only',
            '/airlines': 'GET - List airlines',
            '/cities': 'GET - List cities',
            '/health': 'GET - API health check'
        }
    })

@app.route('/health')
def health_check():
    """API health check"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'available_airlines': len(available_airlines),
        'available_cities': len(available_cities)
    })

@app.route('/airlines')
def get_airlines():
    """Return list of airlines"""
    return jsonify({'airlines': available_airlines, 'count': len(available_airlines)})

@app.route('/cities')
def get_cities():
    """Return list of cities"""
    return jsonify({'cities': available_cities, 'count': len(available_cities)})

# ================================================================
# PREDICTION ENDPOINT
# ================================================================

@app.route('/predict', methods=['POST'])
def predict_flight_prices():
    """Predict prices for all airlines"""
    try:
        data = request.get_json()

        # Validate input
        required_fields = ['date', 'origin', 'destination']
        for f in required_fields:
            if f not in data:
                return jsonify({'error': f'Missing required field: {f}'}), 400

        date = data['date']
        origin = data['origin']
        destination = data['destination']

        # Validate date
        try:
            travel_date = pd.to_datetime(date)
            if travel_date < pd.Timestamp.now():
                return jsonify({'error': 'Date must be in the future'}), 400
        except:
            return jsonify({'error': 'Invalid date format (use YYYY-MM-DD)'}), 400

        # Validate cities
        if origin not in available_cities or destination not in available_cities:
            return jsonify({'error': 'Invalid origin or destination'}), 400
        if origin == destination:
            return jsonify({'error': 'Origin and destination cannot be the same'}), 400

        day_of_week = travel_date.dayofweek
        month = travel_date.month
        day_of_month = travel_date.day
        year = travel_date.year
        is_weekend = 1 if day_of_week >= 4 else 0
        season = get_season(month)

        route_airlines = df_clean[
            (df_clean['origin'] == origin) &
            (df_clean['destination'] == destination)
        ]['airline'].unique()

        if len(route_airlines) == 0:
            return jsonify({'error': f'No flights found {origin}->{destination}'}), 404

        predictions = []

        for airline in route_airlines:
            try:
                airline_data = df_clean[
                    (df_clean['airline'] == airline) &
                    (df_clean['origin'] == origin) &
                    (df_clean['destination'] == destination)
                ]
                avg_duration = airline_data['duration_hours'].mean() if len(airline_data) > 0 else df_clean['duration_hours'].mean()
                avg_stops = airline_data['stops'].mode()[0] if len(airline_data) > 0 and len(airline_data['stops'].mode()) > 0 else 0

                features = pd.DataFrame({
                    'airline': [airline],
                    'origin': [origin],
                    'destination': [destination],
                    'duration_hours': [avg_duration],
                    'stops': [avg_stops],
                    'day_of_week': [day_of_week],
                    'month': [month],
                    'day_of_month': [day_of_month],
                    'year': [year],
                    'is_weekend': [is_weekend],
                    'season': [season],
                    'route': [f"{origin}_{destination}"],
                    'dep_time_minutes': [12 * 60],
                    'arr_time_minutes': [12 * 60 + int(avg_duration * 60)]
                })

                if hasattr(model, 'predict'):
                    if preprocessor is not None:
                        features_processed = preprocessor.transform(features)
                        predicted_price = model.predict(features_processed)[0]
                    else:
                        predicted_price = model.predict(features)[0]
                else:
                    predicted_price = model.predict(features)[0][0]

                min_price = df_clean['price_sar'].quantile(0.05)
                max_price = df_clean['price_sar'].quantile(0.95)
                predicted_price = max(min_price, min(predicted_price, max_price))

                predictions.append({
                    'airline': airline,
                    'predicted_price': round(float(predicted_price), 2),
                    'currency': 'SAR'
                })

            except Exception as e:
                print(f"❌ Error predicting {airline}: {e}")
                continue

        if not predictions:
            return jsonify({'error': 'No predictions generated'}), 500

        predictions.sort(key=lambda x: x['predicted_price'])

        response = {
            'success': True,
            'request': {
                'date': date,
                'origin': origin,
                'destination': destination,
                'day_name': travel_date.strftime('%A'),
                'season': season,
                'is_weekend': bool(is_weekend)
            },
            'predictions': predictions,
            'summary': {
                'total_airlines': len(predictions),
                'cheapest_airline': predictions[0]['airline'],
                'cheapest_price': predictions[0]['predicted_price'],
                'most_expensive_airline': predictions[-1]['airline'],
                'most_expensive_price': predictions[-1]['predicted_price'],
                'average_price': round(np.mean([p['predicted_price'] for p in predictions]), 2)
            },
            'metadata': {
                'model_type': model_info['best_model_name'] if model_info else 'Statistical Fallback',
                'timestamp': datetime.now().isoformat(),
                'prediction_count': len(predictions)
            }
        }
        return jsonify(response)

    except Exception as e:
        print(f"❌ API Error: {e}")
        return jsonify({'success': False, 'error': f'Internal server error: {str(e)}'}), 500

# ================================================================
# CHEAPEST ENDPOINT
# ================================================================

@app.route('/predict_cheapest', methods=['POST'])
def predict_cheapest():
    """Return only the cheapest airline"""
    try:
        data = request.get_json()
        res = predict_flight_prices()
        if res.status_code != 200:
            return res

        res_data = res.get_json()
        if res_data['success'] and res_data['predictions']:
            cheapest = res_data['predictions'][0]
            return jsonify({
                'success': True,
                'cheapest_flight': cheapest,
                'summary': {
                    'total_options': res_data['summary']['total_airlines'],
                    'savings_vs_average': round(res_data['summary']['average_price'] - cheapest['predicted_price'], 2)
                }
            })
        else:
            return jsonify({'success': False, 'error': 'No predictions available'}), 404
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ================================================================
# RUN APP (Render uses PORT variable)
# ================================================================

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("\n" + "="*60)
    print("🚀 FLYSMART AI FLIGHT PRICE PREDICTION API")
    print("="*60)
    print(f"📊 Airlines: {len(available_airlines)} | 🏙️ Cities: {len(available_cities)}")
    print(f"🤖 Model Type: {model_info['best_model_name'] if model_info else 'Statistical Fallback'}")
    print(f"🌐 Running on port {port}...")
    app.run(host='0.0.0.0', port=port)
