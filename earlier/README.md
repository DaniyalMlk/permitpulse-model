# PermitPulse regression

The website scores `ml/ols_model.json`. `ml/ols_days_to_permit.py` refits that file from `data/dob_now_cleaned.csv`.

```bash
python -m pip install -r ml/requirements.txt
python ml/ols_days_to_permit.py
```

The script holds out 30% of the rows with seed 42 and writes the training coefficients. `backend/main.py` loads the new file on startup.
