# Arrhythmia Heart (آریتمی قلب)
AI Lab practical project 01 by Ali Hadi Rafat. A serverless, Persian (RTL) page that shows the **decision boundary** of an arrhythmia classifier: drag a patient across a QT vs LF/HF map, pin a point to compare, and move the threshold to see missed cases and false alarms.

> **Not a medical diagnosis.** Educational use only.

Live demo: https://aloliny.github.io/arrhythmia-heart/

## Results
Random Forest on 4 features: test accuracy 78.0%, AUC 0.857, sensitivity 68.9%. See [MODEL.md](MODEL.md).

## Run
    pip install -r requirements.txt
    python compare_models.py   # model comparison
    python train.py            # builds index.html from template.html
    node check_parity.js       # JavaScript vs Python

## Limitations
The dataset (5000 rows) appears synthetic or rescaled (mean heart rate about 120; `patient_age` ranges 0 to 2) and was not clinically validated. Units are assumed from column names. Results do not generalize to real patients.

## خلاصهٔ فارسی
ابزار آموزشی تشخیص الگوی آریتمی با جنگل تصادفی که کاملاً داخل مرورگر اجرا می‌شود و مرز تصمیم مدل را روی نقشه نشان می‌دهد. دقت آزمون ۷۸٪ و AUC برابر ۰٫۸۵۷ است. **این ابزار تشخیص پزشکی نیست.**
