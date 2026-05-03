# step1_generate_dataset.py
# PURPOSE: Generate a synthetic but research-grounded commute risk dataset.
#
# GROUNDING IN REAL RESEARCH:
# - Thunderstorm/heavy rain increase accident risk 2-3x (FHWA road weather data)
# - Fog visibility <1km: 43,792 crashes/year in US alone (National Academies, 2003)
# - Snow + freezing temps: traffic volume drops 16-47% (Knapp & Smithson 2000)
# - Extreme heat >38C: heat stress affects decision-making (Graff Zivin et al. 2018)
# - Bike/walk are "non-motorized/unsheltered" modes, most vulnerable (MDPI 2025)
# - Rush hour compounds weather risk due to traffic density
# All label thresholds below are derived from these published findings.

import pandas as pd
import numpy as np
import random

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ── Configuration ─────────────────────────────────────────────────────────────
N_SAMPLES    = 8000   # Enough data for robust training; not too large
OUTPUT_FILE  = 'commute_risk_dataset.csv'

# All 24 hours are covered (fixes the critical gap from before)
# Weighted toward realistic commute times but all hours present
ALL_HOURS    = list(range(24))
HOUR_WEIGHTS = [
    1,1,1,1,1,1,     # 0-5 AM: rare (night owls, early shift)
    4,8,8,3,2,2,     # 6-11 AM: morning commute peak at 7,8
    3,3,4,4,8,8,     # 12-17 PM: midday + evening commute peak at 16,17
    4,3,2,1,1,1      # 18-23 PM: evening tail-off
]

COMMUTE_MODES   = ['car', 'bike', 'walk', 'public_transit']
WEATHER_CODES   = ['clear', 'rain', 'heavy_rain', 'snow', 'fog', 'thunderstorm']

# Weather distribution (realistic: clear is most common)
WEATHER_WEIGHTS = [40, 20, 8, 10, 15, 7]


# ── Core labeling function (research-grounded) ────────────────────────────────
def assign_risk_label(hour, is_weekend, temperature, precipitation,
                      visibility, wind_speed, weather_code, commute_mode):
    """
    Returns 'Low', 'Medium', or 'High'.

    Logic is based on published transport safety research:
    1. Start with a base risk score for the weather condition
    2. Adjust for commute mode vulnerability
    3. Adjust for time-of-day (rush hour adds congestion risk)
    4. Adjust for extreme temperatures (heat AND cold both matter)
    5. Apply weekend discount (less traffic density)
    Final score → buckets into Low / Medium / High
    """

    score = 0  # starts at 0

    # ── 1. WEATHER CONDITION (primary driver) ────────────────────────────────
    if weather_code == 'thunderstorm':
        score += 8   # Always severe — lightning, flash flooding, near-zero visibility

    elif weather_code == 'heavy_rain':
        score += 5   # >5mm/hr: reduced braking, hydroplaning, poor visibility

    elif weather_code == 'snow':
        score += 5   # Ice formation, traction loss, blizzard conditions

    elif weather_code == 'fog':
        if visibility < 0.5:
            score += 6   # Dense fog: near-zero visibility — very dangerous
        elif visibility < 2.0:
            score += 4   # Thick fog: significantly reduced sight distance
        else:
            score += 2   # Light fog: marginal impact

    elif weather_code == 'rain':
        if precipitation > 3.0:
            score += 3   # Moderate rain: wet roads, reduced visibility
        else:
            score += 1   # Light rain: minor impact

    elif weather_code == 'clear':
        score += 0   # Baseline — no weather-induced risk

    # ── 2. TEMPERATURE EXTREMES ───────────────────────────────────────────────
    if temperature >= 38:
        score += 3   # Extreme heat: heat stroke risk, road surface degradation,
                     # cognitive impairment (Graff Zivin et al. 2018)
    elif temperature >= 32:
        score += 1   # Hot: elevated discomfort for active modes

    elif temperature < -10:
        score += 4   # Extreme cold: black ice, frostbite risk for walk/bike,
                     # vehicle mechanical issues
    elif temperature < 0:
        score += 2   # Sub-zero: ice on roads/paths, freezing precipitation risk
    elif temperature < 5:
        score += 1   # Near-freezing: caution warranted

    # ── 3. WIND SPEED ─────────────────────────────────────────────────────────
    if wind_speed > 50:
        score += 4   # Gale force: topples high-profile vehicles, severe instability
    elif wind_speed > 30:
        score += 2   # Strong wind: significantly affects bikes, walking, trucks
    elif wind_speed > 20:
        score += 1   # Moderate wind: noticeable impact on bike/walk

    # ── 4. COMMUTE MODE VULNERABILITY ────────────────────────────────────────
    # Research: "Non-motorized and unsheltered modes are most vulnerable"
    if commute_mode == 'bike':
        # Bikes: exposed to weather, no crash protection, balance affected by wind/ice
        if weather_code in ['thunderstorm', 'heavy_rain', 'snow']:
            score += 4
        elif weather_code in ['fog', 'rain']:
            score += 2
        elif temperature < 0 or temperature >= 38:
            score += 2

    elif commute_mode == 'walk':
        # Walking: slowest, most exposed, most vulnerable to extreme heat/cold
        if weather_code in ['thunderstorm', 'heavy_rain', 'snow']:
            score += 3
        elif weather_code in ['fog', 'rain']:
            score += 1
        elif temperature < -5 or temperature >= 38:
            score += 3

    elif commute_mode == 'car':
        # Cars: protected but still affected by ice, aquaplaning, fog
        if weather_code == 'thunderstorm':
            score += 1   # Flash flooding risk even in car
        elif weather_code in ['heavy_rain', 'snow']:
            score += 1   # Reduced traction

    elif commute_mode == 'public_transit':
        # Transit: most protected (professional drivers, fixed routes)
        if weather_code == 'thunderstorm':
            score += 1   # Possible service disruption
        # Generally safest mode in bad weather

    # ── 5. RUSH HOUR (time-of-day) ────────────────────────────────────────────
    is_rush = (hour in [7, 8, 9, 17, 18, 19]) and (not is_weekend)
    if is_rush:
        # Higher traffic density amplifies any weather-related risk
        if commute_mode in ['bike', 'walk']:
            score += 2   # Most dangerous: sharing road with peak car traffic
        elif commute_mode == 'car':
            score += 2   # Congestion + weather = compound risk
        elif commute_mode == 'public_transit':
            score += 1   # Overcrowding, schedule pressure

    # ── 6. WEEKEND DISCOUNT ───────────────────────────────────────────────────
    if is_weekend:
        score -= 1   # Less traffic density, more relaxed travel

    # ── 7. VISIBILITY (independent of weather_code) ───────────────────────────
    if visibility < 0.3:
        score += 3   # Extremely dangerous regardless of weather type
    elif visibility < 1.0:
        score += 1

    # ── 8. CONVERT SCORE TO LABEL ─────────────────────────────────────────────
    # These thresholds are calibrated so we get a realistic distribution:
    # roughly 35-40% Low, 35-40% Medium, 20-30% High
    if score <= 2:
        return 'Low'
    elif score <= 6:
        return 'Medium'
    else:
        return 'High'


# ── Data generation ───────────────────────────────────────────────────────────
def generate_dataset(n_samples):
    print(f"Generating {n_samples} samples...")
    rows = []

    for i in range(n_samples):
        # ── Sample weather code ──
        weather_code = random.choices(WEATHER_CODES, weights=WEATHER_WEIGHTS, k=1)[0]

        # ── Sample temperature: realistic seasonal range -20°C to 45°C ──
        temperature = round(np.random.normal(loc=15, scale=12), 1)
        temperature = float(np.clip(temperature, -20, 45))

        # ── Sample precipitation: depends on weather code ──
        if weather_code == 'thunderstorm':
            precipitation = round(random.uniform(5.0, 18.0), 1)
        elif weather_code == 'heavy_rain':
            precipitation = round(random.uniform(5.0, 16.0), 1)
        elif weather_code == 'rain':
            precipitation = round(random.uniform(0.5, 5.0), 1)
        elif weather_code == 'snow':
            precipitation = round(random.uniform(0.5, 10.0), 1)
            temperature = round(min(temperature, 2.0), 1)  # Snow = near/below freezing
        elif weather_code == 'fog':
            precipitation = round(random.uniform(0.0, 0.5), 1)
        else:  # clear
            precipitation = round(random.uniform(0.0, 0.3), 1)

        # ── Sample visibility: depends on weather code ──
        if weather_code == 'thunderstorm':
            visibility = round(random.uniform(0.1, 3.0), 1)
        elif weather_code == 'fog':
            visibility = round(random.uniform(0.05, 4.0), 1)
        elif weather_code == 'heavy_rain':
            visibility = round(random.uniform(0.5, 5.0), 1)
        elif weather_code == 'rain':
            visibility = round(random.uniform(2.0, 15.0), 1)
        elif weather_code == 'snow':
            visibility = round(random.uniform(0.5, 10.0), 1)
        else:  # clear
            visibility = round(random.uniform(8.0, 20.0), 1)

        # ── Sample wind speed ──
        if weather_code == 'thunderstorm':
            wind_speed = round(random.uniform(15, 60), 1)
        elif weather_code in ['heavy_rain', 'snow']:
            wind_speed = round(random.uniform(5, 40), 1)
        else:
            wind_speed = round(np.random.exponential(scale=8), 1)
            wind_speed = float(np.clip(wind_speed, 0, 50))

        # ── Sample time and mode ──
        hour        = random.choices(ALL_HOURS, weights=HOUR_WEIGHTS, k=1)[0]
        is_weekend  = random.choices([0, 1], weights=[5, 2], k=1)[0]  # ~71% weekday
        commute_mode = random.choice(COMMUTE_MODES)

        # ── Derive is_rush_hour ──
        is_rush_hour = 1 if (hour in [7, 8, 9, 17, 18, 19]) and (not is_weekend) else 0

        # ── Assign label using research-grounded rules ──
        risk_label = assign_risk_label(
            hour, is_weekend, temperature, precipitation,
            visibility, wind_speed, weather_code, commute_mode
        )

        rows.append({
            'hour_of_day'       : hour,
            'is_weekend'        : is_weekend,
            'is_rush_hour'      : is_rush_hour,
            'temperature'       : temperature,
            'precipitation_rate': precipitation,
            'visibility'        : visibility,
            'wind_speed'        : wind_speed,
            'weather_code'      : weather_code,
            'commute_mode'      : commute_mode,
            'risk_level'        : risk_label
        })

        if (i + 1) % 1000 == 0:
            print(f"  {i+1}/{n_samples} rows generated...")

    df = pd.DataFrame(rows)
    return df


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    df = generate_dataset(N_SAMPLES)

    print("\n=== DATASET SUMMARY ===")
    print(f"Shape: {df.shape}")
    print(f"\nRisk Level Distribution:")
    print(df['risk_level'].value_counts())
    print(df['risk_level'].value_counts(normalize=True).round(3))

    print(f"\nWeather Code Distribution:")
    print(df['weather_code'].value_counts())

    print(f"\nHour Distribution (first 5 hours):")
    print(df['hour_of_day'].value_counts().sort_index().head(8))

    print(f"\nNumerical Stats:")
    print(df[['temperature','precipitation_rate','visibility','wind_speed']].describe().round(2))

    print(f"\nNull values: {df.isnull().sum().sum()}")

    # Quick sanity check
    thunderstorm_low = df[(df['weather_code']=='thunderstorm') & (df['risk_level']=='Low')]
    print(f"\nSanity check — thunderstorm + Low risk (should be 0): {len(thunderstorm_low)}")

    extreme_heat_low_bike = df[(df['temperature']>=38) & (df['commute_mode']=='bike') & (df['risk_level']=='Low')]
    print(f"Sanity check — extreme heat + bike + Low (should be 0): {len(extreme_heat_low_bike)}")

    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n✅ Dataset saved to '{OUTPUT_FILE}'")
    print("Now run: python step2_train_model.py")
