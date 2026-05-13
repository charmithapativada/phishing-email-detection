from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import joblib
import pandas as pd
import os
from utils import get_custom_features  # noqa – needed for pickle deserialization

app = Flask(__name__)
CORS(app)

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'phishing_pipeline.pkl')

def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

pipeline = load_model()


@app.route('/')
def index():
    return send_file('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    global pipeline
    if pipeline is None:
        pipeline = load_model()
        if pipeline is None:
            return jsonify({'error': 'Model not trained yet. Run train_model.py first.'}), 500

    try:
        data = request.get_json(force=True)
        email_text = data.get('email', '').strip()

        if not email_text:
            return jsonify({'error': 'No email content provided.'}), 400

        # Pipeline expects a DataFrame with a 'text' column
        input_df = pd.DataFrame({'text': [email_text]})

        prediction = int(pipeline.predict(input_df)[0])
        probabilities = pipeline.predict_proba(input_df)[0]
        risk_score = round(float(probabilities[1]) * 100, 2)

        return jsonify({
            'prediction': 'Phishing' if prediction == 1 else 'Safe',
            'risk_score': risk_score,
            'label': prediction
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'model_loaded': pipeline is not None})


if __name__ == '__main__':
    app.run(debug=True, port=5000)