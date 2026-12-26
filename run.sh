set -e    # stop if any step fails

echo "1. Data"
python src/data.py

echo "2. Tests"
pytest -q

echo "3. Train and quality gate"
python src/train.py

echo "4. Predict"
python src/predict.py