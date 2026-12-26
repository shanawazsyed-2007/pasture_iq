PASTUREIQ FARMER WEB APP — SAMPLE-DATA ML DEMO

START
1. Extract this ZIP to a folder.
2. Double-click start_windows.bat.
3. Keep the command window open. Visit http://127.0.0.1:8000 in Chrome.
4. Enter a 10-digit number, click Generate demo OTP, and use the code shown on screen. No SMS is sent.

WHAT IS INCLUDED
The dashboard has a trained Random Forest prototype for fodder availability, pasture degradation, rotational grazing, recommended rest days, and carrying capacity. Farmer-entered area and herd size are combined with sample climate and vegetation values. The paddock map is a 54-block illustrative colored grid that changes with the selected sample location. It is not a satellite map or a field measurement.

DATA AND LIMITATIONS
All bundled training records and displayed climate/vegetation readings are synthetic demo data. Model scores and predictions are not validated for real farm decisions. Replace the synthetic records with local field measurements before relying on the model. No live weather or live satellite NDVI connection is included.

VOICE
Voice input and spoken output use browser speech features. Availability depends on the browser and device. Voice input usually requires a secure context; use Chrome on localhost.

RETRAINING
Optional retraining: install Python packages with `pip install -r requirements-training.txt`, then run `python train_models.py`. This is only needed to retrain the models.
