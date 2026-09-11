# ATMOS — Weather Condition Predictor

Responsive glassmorphism + claymorphism weather dashboard based on the supplied Random Forest + XGBoost ensemble pipeline.

## Run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```
Open `http://localhost:5000`.

## Model
The included `model/weather_ensemble.joblib` is a compact, faster retrain using the user-enterable fields from the supplied pipeline plus cyclical time/wind features and the same rain proxy concept. The original pipeline's weather labels are preserved: Clear, Cloudy, Light Rain, Moderate Rain, Heavy Rain, Thunderstorm.

The browser never runs the ML model: inference happens once on the Flask server and the UI updates without page reloads.
