import csv
import json
import os
import statistics
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Real Gujarat Revenue Department average residential benchmarks (Converted to per SqFt)
JANTRI_DEFAULTS = {
    "Ahmedabad": 4460,
    "Gandhinagar": 3900,
    "Surat": 3530,
    "Vadodara": 2780,
    "Rajkot": 2410
}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "advanced_property_price_dataset.csv")
MODEL_PKL_PATH = os.path.join(BASE_DIR, "random_forest_house_model.pkl")
ENCODER_PKL_PATH = os.path.join(BASE_DIR, "district_encoder.pkl")
MODEL_JSON_PATH = os.path.join(BASE_DIR, "random_forest_model.json")


class JsonLabelEncoder:
    """Lightweight label encoder loaded from exported JSON metadata."""
    def __init__(self, classes):
        self.classes_ = list(classes)


class JsonRandomForestModel:
    """Pure-Python evaluator for the trained scikit-learn RandomForestRegressor."""
    def __init__(self, payload):
        self.n_estimators = int(payload['n_estimators'])
        self.feature_names_in_ = list(payload['feature_names'])
        self.feature_importances_ = list(payload['feature_importances'])
        self._trees = payload['trees']

    def predict(self, rows):
        results = []
        for row in rows:
            total = 0.0
            for tree in self._trees:
                node = 0
                cl = tree['cl']
                cr = tree['cr']
                feat = tree['f']
                th = tree['th']
                while cl[node] != -1:
                    if row[feat[node]] <= th[node]:
                        node = cl[node]
                    else:
                        node = cr[node]
                total += tree['v'][node]
            results.append(total / self.n_estimators)
        return results


# Load ML assets safely with portable JSON fallback and heuristic failover
HAS_ML = False
ML_BACKEND = None
ML_LOAD_ERROR = None
model = None
le_district = None
pd = None
districts = sorted(list(JANTRI_DEFAULTS.keys()))

try:
    import pandas as pd_mod
    import joblib
    pd = pd_mod
    try:
        model = joblib.load(MODEL_PKL_PATH)
        le_district = joblib.load(ENCODER_PKL_PATH)
        districts = sorted(list(le_district.classes_))
        HAS_ML = True
        ML_BACKEND = "sklearn_pickle"
        print("[ML Core] Machine Learning Model loaded successfully from pickle.")
    except Exception as e:
        ML_LOAD_ERROR = f"Pickle load failed: {e}"
        print(f"[ML Warning] {ML_LOAD_ERROR}")
except ImportError as e:
    ML_LOAD_ERROR = f"ML packages unavailable: {e}"
    print(f"[ML Info] {ML_LOAD_ERROR}")

if not HAS_ML and os.path.exists(MODEL_JSON_PATH):
    try:
        with open(MODEL_JSON_PATH, mode='r', encoding='utf-8') as f:
            model_payload = json.load(f)
        model = JsonRandomForestModel(model_payload)
        le_district = JsonLabelEncoder(model_payload['classes'])
        districts = sorted(list(le_district.classes_))
        HAS_ML = True
        ML_BACKEND = "json_random_forest"
        ML_LOAD_ERROR = None
        print("[ML Core] Machine Learning Model loaded successfully from portable JSON.")
    except Exception as e:
        ML_LOAD_ERROR = f"JSON model load failed: {e}"
        print(f"[ML Warning] {ML_LOAD_ERROR}")


def load_dataset_records():
    """Load property records from the local CSV dataset."""
    records = []
    if not os.path.exists(DATASET_PATH):
        return records
    with open(DATASET_PATH, mode='r', encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append({
                'property_id': row['property_id'],
                'district': row['district'],
                'jantri_rate_per_sqft': round(float(row['jantri_rate_per_sqft']), 2),
                'total_sqft': int(float(row['total_sqft'])),
                'bhk': int(float(row['bhk'])),
                'furnished_status': int(float(row['furnished_status'])),
                'age_of_building_years': int(float(row['age_of_building_years'])),
                'lift_available': int(float(row['lift_available'])),
                'floor_no': int(float(row['floor_no'])),
                'price_lakhs': round(float(row['price_lakhs']), 2),
            })
    return records


def build_market_summary(records, district_filter=None, bhk_filter=None):
    """Compute district-level aggregations and filtered comparable listings."""
    by_district = {}
    for rec in records:
        by_district.setdefault(rec['district'], []).append(rec)

    district_stats = []
    for dist in sorted(by_district.keys()):
        rows = by_district[dist]
        prices = [r['price_lakhs'] for r in rows]
        areas = [r['total_sqft'] for r in rows]
        jantris = [r['jantri_rate_per_sqft'] for r in rows]
        ppsf = [(r['price_lakhs'] * 100000.0) / r['total_sqft'] for r in rows if r['total_sqft'] > 0]
        district_stats.append({
            'district': dist,
            'count': len(rows),
            'default_jantri': JANTRI_DEFAULTS.get(dist, 3000),
            'avg_price_lakhs': round(statistics.mean(prices), 2),
            'median_price_lakhs': round(statistics.median(prices), 2),
            'min_price_lakhs': round(min(prices), 2),
            'max_price_lakhs': round(max(prices), 2),
            'avg_sqft': round(statistics.mean(areas)),
            'avg_jantri': round(statistics.mean(jantris)),
            'avg_price_per_sqft': round(statistics.mean(ppsf)) if ppsf else 0
        })

    filtered = records
    if district_filter and district_filter != 'All':
        filtered = [r for r in filtered if r['district'] == district_filter]
    if bhk_filter and bhk_filter != 'All':
        try:
            bhk_int = int(bhk_filter)
            filtered = [r for r in filtered if r['bhk'] == bhk_int]
        except ValueError:
            pass

    feature_importances = []
    if HAS_ML and hasattr(model, 'feature_importances_'):
        names = list(getattr(model, 'feature_names_in_', [
            'district', 'jantri_rate_per_sqft', 'total_sqft', 'bhk',
            'furnished_status', 'age_of_building_years', 'lift_available', 'floor_no'
        ]))
        label_map = {
            'total_sqft': 'Total Area (SqFt)',
            'jantri_rate_per_sqft': 'Zone Jantri Rate',
            'district': 'Municipal District',
            'age_of_building_years': 'Building Age',
            'bhk': 'Room Format (BHK)',
            'floor_no': 'Floor Level',
            'lift_available': 'Elevator Availability',
            'furnished_status': 'Furnishing Status'
        }
        for name, imp in zip(names, model.feature_importances_):
            feature_importances.append({
                'feature': str(name),
                'label': label_map.get(str(name), str(name)),
                'importance_pct': round(float(imp) * 100.0, 2)
            })
        feature_importances.sort(key=lambda x: x['importance_pct'], reverse=True)

    return {
        'total_records': len(records),
        'filtered_count': len(filtered),
        'district_stats': district_stats,
        'records': filtered[:100],
        'model_info': {
            'has_ml': HAS_ML,
            'model_type': 'RandomForestRegressor' if HAS_ML else 'Heuristic Fallback',
            'n_estimators': int(getattr(model, 'n_estimators', 0)) if HAS_ML else 0,
            'feature_importances': feature_importances,
            'load_error': ML_LOAD_ERROR
        }
    }


@app.route('/')
def home():
    return render_template('index.html', districts=districts, has_ml=HAS_ML)


@app.route('/debug_log', methods=['POST'])
def debug_log():
    try:
        data = request.get_json() or {}
        log_msg = data.get('log', '')
        with open('js_debug.log', 'a', encoding='utf-8') as f:
            f.write(log_msg + '\n')
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})


@app.route('/get_jantri', methods=['GET'])
def get_jantri():
    # API endpoint to serve true default Jantri data asynchronously to the UI front-end
    district = request.args.get('district')
    default_rate = JANTRI_DEFAULTS.get(district, 3000)
    return jsonify({'default_jantri': default_rate})


@app.route('/api/market-data', methods=['GET'])
def api_market_data():
    try:
        district_filter = request.args.get('district', 'All')
        bhk_filter = request.args.get('bhk', 'All')
        records = load_dataset_records()
        summary = build_market_summary(records, district_filter=district_filter, bhk_filter=bhk_filter)
        return jsonify({'success': True, **summary})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.after_request
def add_header(response):
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, post-check=0, pre-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '-1'
    return response


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'success': False, 'error': 'Invalid JSON request payload.'}), 400

        print(f"[BACKEND] Predict payload: {data}")

        district_name = data.get('district')
        if district_name not in districts:
            return jsonify({'success': False, 'error': 'Please select a supported Gujarat municipal district.'}), 400

        try:
            jantri = float(data.get('jantri'))
            sqft = float(data.get('sqft'))
            bhk = int(data.get('bhk'))
            furnishing_tier = int(data.get('furnishing_status'))  # 0=Unfurnished, 1=Semi-Furnished, 2=Fully Furnished
            age = int(data.get('age'))
            has_lift = int(data.get('lift'))
            floor = int(data.get('floor'))
        except (TypeError, ValueError):
            return jsonify({'success': False, 'error': 'All numeric property attributes must be valid numbers.'}), 400

        construction_status = data.get('construction_status', 'ready')
        if construction_status not in ('ready', 'under_construction'):
            return jsonify({'success': False, 'error': 'Invalid construction status value.'}), 400

        if not (500 <= jantri <= 50000):
            return jsonify({'success': False, 'error': 'Zone Jantri rate must be between Rs 500 and Rs 50,000 per SqFt.'}), 400
        if not (300 <= sqft <= 8000):
            return jsonify({'success': False, 'error': 'Total area must be between 300 and 8,000 SqFt.'}), 400
        if bhk not in (1, 2, 3, 4):
            return jsonify({'success': False, 'error': 'Room configuration must be 1, 2, 3, or 4 BHK.'}), 400
        if furnishing_tier not in (0, 1, 2):
            return jsonify({'success': False, 'error': 'Invalid furnishing tier selection.'}), 400
        if not (0 <= age <= 60):
            return jsonify({'success': False, 'error': 'Building age must be between 0 and 60 years.'}), 400
        if has_lift not in (0, 1):
            return jsonify({'success': False, 'error': 'Invalid elevator availability flag.'}), 400
        if not (1 <= floor <= 50):
            return jsonify({'success': False, 'error': 'Floor level must be between 1 and 50.'}), 400

        if HAS_ML:
            try:
                encoded_dist = list(le_district.classes_).index(district_name)
            except ValueError:
                encoded_dist = 0

            # Translate the three UI choices into the binary status column the core model was trained on
            # 0 = Unfurnished/Semi, 1 = Premium Fully Furnished
            model_furnished_flag = 1 if furnishing_tier == 2 else 0

            if ML_BACKEND == "sklearn_pickle" and pd is not None:
                input_data = pd.DataFrame([{
                    'district': encoded_dist,
                    'jantri_rate_per_sqft': jantri,
                    'total_sqft': sqft,
                    'bhk': bhk,
                    'furnished_status': model_furnished_flag,
                    'age_of_building_years': age,
                    'lift_available': has_lift,
                    'floor_no': floor
                }])
                base_prediction = float(model.predict(input_data)[0])
            else:
                feature_row = [
                    encoded_dist,
                    jantri,
                    sqft,
                    bhk,
                    model_furnished_flag,
                    age,
                    has_lift,
                    floor
                ]
                base_prediction = float(model.predict([feature_row])[0])
        else:
            # Fallback heuristic calculation matching model behaviors
            base_prediction = (jantri * sqft / 100000) * 1.25
            bhk_mod = 1.0 + (bhk - 2) * 0.15
            age_mod = max(0.65, 1.0 - (age * 0.015))
            base_prediction = base_prediction * bhk_mod * age_mod

        # Fixed independent multi-tier interior premium rules
        furniture_premium = 0.0
        if furnishing_tier == 1:
            furniture_premium = 1.50 * bhk
        elif furnishing_tier == 2:
            if bhk == 1:
                furniture_premium = 2.50
            elif bhk == 2:
                furniture_premium = 4.50
            elif bhk == 3:
                furniture_premium = 6.50
            else:
                furniture_premium = 9.00

        # Accessibility premium parameters
        lift_penalty = 0.0
        lift_premium = 0.0
        if floor > 3 and has_lift == 0:
            lift_penalty = -5.50 * (floor - 3)
        elif has_lift == 1:
            lift_premium = 0.50 * floor

        calculated_price = base_prediction + lift_premium + furniture_premium + lift_penalty

        # Dynamic pipeline value depreciation / future premium rules
        appreciation_forecast = 0.0
        project_note = "Ready-to-move residential property valuation."

        if construction_status == 'under_construction':
            calculated_price = calculated_price * 0.92
            future_compounded = calculated_price * ((1 + 0.075) ** 3)
            appreciation_forecast = future_compounded - calculated_price
            project_note = "Under-construction estimate applies an 8% early-entry markdown and a 3-year appreciation projection at 7.5% p.a."

        # Baseline legal valuation floor parameter via Jantri formulation
        jantri_floor_limit = (jantri * sqft / 100000)
        safety_applied = False
        if calculated_price < jantri_floor_limit:
            calculated_price = jantri_floor_limit * 1.15
            safety_applied = True

        rate_per_sqft = round((calculated_price * 100000.0) / sqft)

        return jsonify({
            'success': True,
            'final_price': round(calculated_price, 2),
            'base_structural': round(base_prediction, 2),
            'furniture_addon': round(furniture_premium, 2),
            'elevation_delta': round(lift_premium + lift_penalty, 2),
            'future_appreciation': round(appreciation_forecast, 2),
            'jantri_floor_limit': round(jantri_floor_limit, 2),
            'rate_per_sqft': rate_per_sqft,
            'project_note': project_note,
            'safety_applied': safety_applied,
            'model_source': 'Random Forest Regressor' if HAS_ML else 'Mathematical Fallback'
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=5000)
