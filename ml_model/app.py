# app.py
# Flask API for Commute Risk Prediction
# Works with the model trained by step2_train_model.py

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

# ── Load model ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'commute_risk_model.pkl')

try:
    save_data  = joblib.load(MODEL_PATH)
    pipeline   = save_data['pipeline']
    model_name = save_data['model_name']
    classes    = save_data['target_classes']
    test_acc   = save_data['test_accuracy']
    cv_mean    = save_data['cv_mean']
    print(f"✅ Model loaded: {model_name}")
    print(f"   CV Accuracy  : {cv_mean:.4f}")
    print(f"   Test Accuracy: {test_acc:.4f}")
    print(f"   Classes      : {classes}")
except Exception as e:
    print(f"❌ Model load failed: {e}")
    print(f"   Expected model at: {MODEL_PATH}")
    print("   Run step2_train_model.py first!")
    pipeline = None


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return jsonify({
        'service'      : 'Commute Risk Predictor API',
        'status'       : 'running',
        'model_loaded' : pipeline is not None,
        'model'        : model_name if pipeline else 'not loaded',
        'test_accuracy': f"{test_acc:.4f}" if pipeline else 'N/A',
        'endpoints'    : {'/predict': 'POST', '/health': 'GET'}
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status'      : 'healthy',
        'model_loaded': pipeline is not None,
        'timestamp'   : datetime.now().isoformat()
    })


@app.route('/predict', methods=['POST'])
def predict():
    if pipeline is None:
        return jsonify({'error': 'Model not loaded. Run step2_train_model.py first.'}), 500

    try:
        data = request.get_json(force=True)
        if data is None:
            return jsonify({'error': 'No JSON body received'}), 400

        # ── Validate required fields ──────────────────────────────────────────
        required = ['hour_of_day', 'temperature', 'precipitation_rate',
                    'visibility', 'wind_speed', 'weather_code', 'commute_mode']
        for field in required:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400

        # ── Extract and validate values ───────────────────────────────────────
        hour         = int(data['hour_of_day'])
        temperature  = float(data['temperature'])
        precipitation = float(data['precipitation_rate'])
        visibility   = float(data['visibility'])
        wind_speed   = float(data['wind_speed'])
        weather_code = str(data['weather_code']).lower().strip()
        commute_mode = str(data['commute_mode']).lower().strip()
        is_weekend   = int(data.get('is_weekend', 0))

        # ── Bounds checks ─────────────────────────────────────────────────────
        if not 0 <= hour <= 23:
            return jsonify({'error': 'hour_of_day must be 0-23'}), 400
        if not -30 <= temperature <= 55:
            return jsonify({'error': 'temperature out of range (-30 to 55°C)'}), 400
        if visibility < 0:
            return jsonify({'error': 'visibility must be >= 0'}), 400
        if precipitation < 0:
            return jsonify({'error': 'precipitation_rate must be >= 0'}), 400

        # ── Derive is_rush_hour ───────────────────────────────────────────────
        is_rush_hour = 1 if (hour in [7, 8, 9, 17, 18, 19]) and (not is_weekend) else 0

        # ── Build feature row ─────────────────────────────────────────────────
        row = pd.DataFrame([{
            'hour_of_day'       : hour,
            'is_weekend'        : is_weekend,
            'is_rush_hour'      : is_rush_hour,
            'temperature'       : temperature,
            'precipitation_rate': precipitation,
            'visibility'        : visibility,
            'wind_speed'        : wind_speed,
            'weather_code'      : weather_code,
            'commute_mode'      : commute_mode
        }])

        # ── Predict ───────────────────────────────────────────────────────────
        prediction  = pipeline.predict(row)[0]
        probas      = pipeline.predict_proba(row)[0]
        probabilities = {cls: round(float(p), 4) for cls, p in zip(classes, probas)}
        confidence  = float(max(probas))

        # ── Generate human-readable output ────────────────────────────────────
        input_summary = {
            'hour_of_day': hour, 'is_weekend': is_weekend, 'is_rush_hour': is_rush_hour,
            'temperature': temperature, 'precipitation_rate': precipitation,
            'visibility': visibility, 'wind_speed': wind_speed,
            'weather_code': weather_code, 'commute_mode': commute_mode
        }

        risk_factors    = get_risk_factors(input_summary)
        recommendations = get_recommendations(prediction, input_summary)

        print(f"✅ Prediction: {prediction} ({confidence:.1%}) | "
              f"{weather_code}, {commute_mode}, {temperature}°C, hour={hour}")

        return jsonify({
            'risk_level'      : prediction,
            'confidence'      : round(confidence, 4),
            'probabilities'   : probabilities,
            'risk_factors'    : risk_factors,
            'recommendations' : recommendations,
            'input_parameters': input_summary,
            'model_used'      : model_name
        })

    except (ValueError, TypeError) as e:
        return jsonify({'error': f'Invalid input value: {str(e)}'}), 400
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500


# ── Risk factor explanations ──────────────────────────────────────────────────
def get_risk_factors(d):
    factors = []

    if d['weather_code'] == 'thunderstorm':
        factors.append('⛈️ Active thunderstorm — lightning, flash flooding risk')
    elif d['weather_code'] == 'heavy_rain':
        factors.append('🌧️ Heavy rainfall — hydroplaning and reduced braking distance')
    elif d['weather_code'] == 'snow':
        factors.append('❄️ Snowfall — ice formation and traction loss')
    elif d['weather_code'] == 'fog':
        if d['visibility'] < 1.0:
            factors.append(f'🌫️ Dense fog — extremely poor visibility ({d["visibility"]} km)')
        else:
            factors.append(f'🌫️ Foggy conditions — reduced visibility ({d["visibility"]} km)')
    elif d['weather_code'] == 'rain':
        factors.append('🌦️ Rain — wet road surface')

    if d['temperature'] >= 38:
        factors.append(f'🌡️ Extreme heat ({d["temperature"]}°C) — heat stress and road degradation')
    elif d['temperature'] < -10:
        factors.append(f'🥶 Extreme cold ({d["temperature"]}°C) — black ice and frostbite risk')
    elif d['temperature'] < 0:
        factors.append(f'🌡️ Sub-zero temperature ({d["temperature"]}°C) — ice on surfaces')

    if d['wind_speed'] > 40:
        factors.append(f'💨 Gale-force winds ({d["wind_speed"]} km/h) — severe instability')
    elif d['wind_speed'] > 25:
        factors.append(f'💨 Strong winds ({d["wind_speed"]} km/h)')

    if d['is_rush_hour']:
        factors.append('🚗 Rush hour — peak traffic density compounds weather risk')

    if d['commute_mode'] in ['bike', 'walk']:
        factors.append(f'🚶 {d["commute_mode"].capitalize()} is an exposed, unsheltered mode')

    if d['precipitation_rate'] > 8:
        factors.append(f'🌊 Very heavy precipitation ({d["precipitation_rate"]} mm/hr)')

    return factors[:5]  # Return top 5


# ── Recommendations ───────────────────────────────────────────────────────────
def get_recommendations(risk_level, d):
    base = {
        'Low'   : ['✅ Conditions are safe — travel normally',
                   '🕐 Standard travel time is sufficient',
                   '📱 Stay updated on any forecast changes'],
        'Medium': ['⏱️ Allow 10-15 extra minutes for your journey',
                   '👁️ Stay alert and adjust your speed to conditions',
                   '📻 Check live traffic and weather updates before leaving'],
        'High'  : ['⚠️ Seriously consider postponing or rescheduling',
                   '⏱️ Allow 30+ extra minutes if you must travel',
                   '🔄 Consider switching to a safer transport mode',
                   '📞 Let someone know your route and expected arrival time']
    }

    recs = list(base.get(risk_level, []))

    # Mode-specific additions
    mode = d['commute_mode']
    wc   = d['weather_code']
    temp = d['temperature']
    prec = d['precipitation_rate']

    if mode == 'bike':
        if risk_level in ['Medium', 'High']:
            recs.append('🚲 Reduce speed and increase stopping distance on wet/icy roads')
        if wc in ['rain', 'heavy_rain', 'thunderstorm']:
            recs.append('🌂 Wear full waterproof gear — jacket, trousers, gloves')
        if temp < 0:
            recs.append('🧤 Wear thermal gloves — cold hands reduce brake reaction time')
        if d['wind_speed'] > 25:
            recs.append('💨 Be prepared for crosswinds — grip handlebars firmly')

    elif mode == 'walk':
        if temp >= 35:
            recs.append('💧 Carry water — dehydration risk in extreme heat')
            recs.append('🕶️ Wear sunscreen and a hat; seek shade where possible')
        if temp < 0:
            recs.append('🧥 Dress in warm layers; cover all exposed skin')
        if wc in ['rain', 'heavy_rain']:
            recs.append('🌂 Use a waterproof umbrella or rain jacket')
        if d['visibility'] < 1.0:
            recs.append('🔦 Carry a light or wear reflective clothing')

    elif mode == 'car':
        if wc in ['rain', 'heavy_rain', 'thunderstorm']:
            recs.append('🚗 Increase following distance — wet roads triple stopping distance')
        if temp < 0:
            recs.append('🧊 Watch for black ice especially on bridges and overpasses')
        if wc == 'fog':
            recs.append('💡 Use fog lights (low beam), NOT high beam')
        if d['wind_speed'] > 40:
            recs.append('🌀 Grip steering wheel firmly; crosswinds are dangerous at speed')

    elif mode == 'public_transit':
        if risk_level in ['Medium', 'High']:
            recs.append('📱 Check real-time app for service disruptions before leaving')
        if wc == 'thunderstorm':
            recs.append('🏠 Wait indoors at the stop — avoid open platforms during lightning')
        if temp >= 35:
            recs.append('💧 Carry water for the journey — transit can be hot')

    return recs[:6]


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🚗 Commute Risk Predictor API")
    print(f"   Model file: {MODEL_PATH}")
    print("   Running at: http://localhost:5000")
    print("   /predict  : POST")
    print("   /health   : GET\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
