set -e    # stop if any step fails

echo "1. Data"
python src/data.py

echo "2. Tests"
pytest -q

echo "3. Train"
python src/train.py

echo "4. Promote"
python src/promote.py

echo "5. Quality gate"
python src/evaluate.py

echo "6. Predict"
python src/predict.py
