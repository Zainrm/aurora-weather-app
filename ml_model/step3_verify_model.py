# step3_verify_model.py
# PURPOSE: Verify the saved model works correctly BEFORE running Flask.
# Tests every commute mode + several weather scenarios.
# If this script passes, Flask will work too.

import joblib
import pandas as pd
import numpy as np

MODEL_FILE = 'commute_risk_model.pkl'

print("=" * 60)
print("MODEL VERIFICATION TESTS")
print("=" * 60)

# ── Load model ────────────────────────────────────────────────────────────────
save_data   = joblib.load(MODEL_FILE)
pipeline    = save_data['pipeline']
classes     = save_data['target_classes']

print(f"Model         : {save_data['model_name']}")
print(f"CV Accuracy   : {save_data['cv_mean']:.4f} ± {save_data['cv_std']:.4f}")
print(f"Test Accuracy : {save_data['test_accuracy']:.4f}")
print(f"Classes       : {classes}")


# ── Test cases ────────────────────────────────────────────────────────────────
# Each test case has: expected_risk, and input features
# These are "sanity checks" — we know what the answer SHOULD be

test_cases = [
    {
        'name'    : 'Thunderstorm, bike, rush hour → MUST be High',
        'expected': 'High',
        'input'   : {'hour_of_day': 8, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': 18.0, 'precipitation_rate': 12.0,
                     'visibility': 0.5, 'wind_speed': 40.0,
                     'weather_code': 'thunderstorm', 'commute_mode': 'bike'}
    },
    {
        'name'    : 'Clear sky, car, mild temp → MUST be Low',
        'expected': 'Low',
        'input'   : {'hour_of_day': 14, 'is_weekend': 0, 'is_rush_hour': 0,
                     'temperature': 20.0, 'precipitation_rate': 0.0,
                     'visibility': 15.0, 'wind_speed': 5.0,
                     'weather_code': 'clear', 'commute_mode': 'car'}
    },
    {
        'name'    : 'Heavy rain, walk → MUST be High',
        'expected': 'High',
        'input'   : {'hour_of_day': 17, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': 12.0, 'precipitation_rate': 8.0,
                     'visibility': 2.0, 'wind_speed': 20.0,
                     'weather_code': 'heavy_rain', 'commute_mode': 'walk'}
    },
    {
        'name'    : 'Snow, sub-zero, bike → MUST be High',
        'expected': 'High',
        'input'   : {'hour_of_day': 8, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': -5.0, 'precipitation_rate': 4.0,
                     'visibility': 3.0, 'wind_speed': 15.0,
                     'weather_code': 'snow', 'commute_mode': 'bike'}
    },
    {
        'name'    : 'Extreme heat 40°C, walk → MUST be High or Medium',
        'expected': ['High', 'Medium'],
        'input'   : {'hour_of_day': 13, 'is_weekend': 0, 'is_rush_hour': 0,
                     'temperature': 40.0, 'precipitation_rate': 0.0,
                     'visibility': 18.0, 'wind_speed': 3.0,
                     'weather_code': 'clear', 'commute_mode': 'walk'}
    },
    {
        'name'    : 'Clear, weekend, car → MUST be Low',
        'expected': 'Low',
        'input'   : {'hour_of_day': 11, 'is_weekend': 1, 'is_rush_hour': 0,
                     'temperature': 22.0, 'precipitation_rate': 0.0,
                     'visibility': 18.0, 'wind_speed': 6.0,
                     'weather_code': 'clear', 'commute_mode': 'car'}
    },
    {
        'name'    : 'Dense fog, visibility 0.2km, bike → MUST be High',
        'expected': 'High',
        'input'   : {'hour_of_day': 7, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': 8.0, 'precipitation_rate': 0.1,
                     'visibility': 0.2, 'wind_speed': 5.0,
                     'weather_code': 'fog', 'commute_mode': 'bike'}
    },
    {
        'name'    : 'Midnight, clear, car → MUST be Low',
        'expected': 'Low',
        'input'   : {'hour_of_day': 2, 'is_weekend': 1, 'is_rush_hour': 0,
                     'temperature': 15.0, 'precipitation_rate': 0.0,
                     'visibility': 16.0, 'wind_speed': 4.0,
                     'weather_code': 'clear', 'commute_mode': 'car'}
    },
    {
        'name'    : 'Moderate rain, public_transit, rush hour → Low or Medium',
        'expected': ['Low', 'Medium'],
        'input'   : {'hour_of_day': 8, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': 14.0, 'precipitation_rate': 2.5,
                     'visibility': 6.0, 'wind_speed': 12.0,
                     'weather_code': 'rain', 'commute_mode': 'public_transit'}
    },
    {
        'name'    : 'Extreme cold -15°C, bike → MUST be High',
        'expected': 'High',
        'input'   : {'hour_of_day': 8, 'is_weekend': 0, 'is_rush_hour': 1,
                     'temperature': -15.0, 'precipitation_rate': 0.5,
                     'visibility': 10.0, 'wind_speed': 10.0,
                     'weather_code': 'clear', 'commute_mode': 'bike'}
    },
]

# ── Run tests ─────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RUNNING SANITY TEST CASES")
print("=" * 60)

passed = 0
failed = 0

for tc in test_cases:
    row = pd.DataFrame([tc['input']])
    prediction  = pipeline.predict(row)[0]
    probas      = pipeline.predict_proba(row)[0]
    prob_dict   = dict(zip(classes, [round(p, 3) for p in probas]))
    confidence  = round(max(probas) * 100, 1)

    expected = tc['expected']
    if isinstance(expected, list):
        ok = prediction in expected
    else:
        ok = prediction == expected

    status = "✅ PASS" if ok else "❌ FAIL"
    if ok:
        passed += 1
    else:
        failed += 1

    print(f"\n{status} | {tc['name']}")
    print(f"         Predicted: {prediction} ({confidence}% confidence)")
    print(f"         Expected : {expected}")
    print(f"         Proba    : {prob_dict}")

print("\n" + "=" * 60)
print(f"RESULTS: {passed} passed, {failed} failed out of {len(test_cases)} tests")

if failed == 0:
    print("✅ All tests passed. Flask API will work correctly.")
    print("Now run: python app.py")
else:
    print("⚠️  Some tests failed.")
    print("   This may indicate the labeling logic and model disagree on edge cases.")
    print("   Check the failed cases — if the prediction is reasonable, it may be fine.")
    print("   If core cases fail (thunderstorm=Low, clear=High), re-run step1 + step2.")
print("=" * 60)
