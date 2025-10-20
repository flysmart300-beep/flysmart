# ================================================================
# FlySmart AI - Flight Price Prediction API (Render Deployment)
# ================================================================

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
# Helper Functions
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

print("📊 Loading dataset and model files...")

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
    print(f"✅ Dataset loaded successfully: {df.shape}")
except Exception as e:
    print(f"❌ Dataset load error: {e}")
    df_clean = pd.DataFrame()

try:
    model_info = joblib.load(MODEL_INFO_PATH)
    print("✅ Model info loaded")

    if model_info.get('best_model_name') == 'Deep Learning':
        try:
            from tensorflow.keras.models import load_model
            model = load_model(DL_MODEL_PATH)
            print("✅ Deep Learning model loaded")
        except Exception as e:
            print(f"❌ Error loading DL model: {e}")
            model = model_info.get('best_model')
    else:
        model = model_info.get('best_model')
        print(f"✅ Loaded {model_info['best_model_name']} model")

    if 'preprocessor' in model_info:
        preprocessor = model_info['preprocessor']
except Exception as e:
    print(f"❌ Model load error: {e}")

# ================================================================
# Statistical Fallback (if no model)
# ================================================================

if model is None:
    print("⚠️ Using statistical fallback model")

    class StatisticalModel:
        def __init__(self, df_clean):
            self.df_clean = df_clean
            self.route_stats = df_clean.groupby(['airline', 'origin', 'destination']).agg({
                'price_sar': 'mean',
                'duration_hours': 'mean'
            }).reset_index()

        def predict(self, features):
            try:
                airline = features['airline'].iloc[0]
                origin = features['origin'].iloc[0]
                destination = features['destination'].iloc[0]
                stats = self.route_stats[
                    (self.route_stats['airline'] == airline) &
                    (self.route_stats['origin'] == origin) &
                    (self.route_stats['destination'] == destination)
                ]
                base_price = stats['price_sar'].mean() if len(stats) > 0 else self.df_clean['price_sar'].mean()
                if features['is_weekend'].iloc[0]:
                    base_price *= 1.1
                return np.array([[base_price]])
            except:
                return np.array([[self.df_clean['price_sar'].mean()]])

    model = StatisticalModel(df_clean)

# ================================================================
# Flask App Initialization
# ================================================================

app = Flask(__name__)
CORS(app)

@app.route('/')
def home():
    return jsonify({
        'message': 'FlySmart AI Flight Price Prediction API',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Predict flight prices',
            '/predict_cheapest': 'POST - Get cheapest flight',
            '/airlines': 'GET - List airlines',
            '/cities': 'GET - List cities',
            '/health': 'GET - API health check'
        }
    })

@app.route('/health')
def health():
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat(),
        'model_loaded': model is not None,
        'airlines_count': len(available_airlines),
        'cities_count': len(available_cities)
    })

@app.route('/airlines')
def airlines():
    return jsonify({'airlines': available_airlines})

@app.route('/cities')
def cities():
    return jsonify({'cities': available_cities})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        date = data.get('date')
        origin = data.get('origin')
        destination = data.get('destination')

        if not date or not origin or not destination:
            return jsonify({'error': 'Missing required fields'}), 400

        travel_date = pd.to_datetime(date)
        if travel_date < pd.Timestamp.now():
            return jsonify({'error': 'Date must be in the future'}), 400

        if origin == destination:
            return jsonify({'error': 'Origin and destination cannot be same'}), 400

        day_of_week = travel_date.dayofweek
        is_weekend = int(day_of_week >= 4)
        month = travel_date.month
        season = get_season(month)

        route_airlines = df_clean[
            (df_clean['origin'] == origin) &
            (df_clean['destination'] == destination)
        ]['airline'].unique()

        if len(route_airlines) == 0:
            return jsonify({'error': f'No flights found {origin}->{destination}'}), 404

        predictions = []
        for airline in route_airlines:
            features = pd.DataFrame({
                'airline': [airline],
                'origin': [origin],
                'destination': [destination],
                'is_weekend': [is_weekend]
            })
            if hasattr(model, 'predict'):
                pred = model.predict(features)
                predicted_price = float(pred[0][0]) if isinstance(pred, np.ndarray) else float(pred[0])
            else:
                predicted_price = float(df_clean['price_sar'].mean())

            predictions.append({'airline': airline, 'predicted_price': round(predicted_price, 2), 'currency': 'SAR'})

        predictions.sort(key=lambda x: x['predicted_price'])
        return jsonify({
            'success': True,
            'request': data,
            'predictions': predictions,
            'summary': {
                'cheapest_airline': predictions[0]['airline'],
                'cheapest_price': predictions[0]['predicted_price'],
                'average_price': round(np.mean([p['predicted_price'] for p in predictions]), 2)
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/predict_cheapest', methods=['POST'])
def predict_cheapest():
    res = predict().get_json()
    if not res.get('success'):
        return jsonify(res), 400
    cheapest = res['predictions'][0]
    return jsonify({
        'success': True,
        'cheapest_flight': cheapest,
        'summary': res['summary']
    })

# ================================================================
# Run App (Render uses PORT env variable)
# ================================================================

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    print(f"🚀 Starting FlySmart API on port {port}")
    app.run(host='0.0.0.0', port=port)
