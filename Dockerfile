FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .

# Only the detector code the demo needs. detectors/distilbert.py and models/
# (DistilBERT) are lab-only and are deliberately left out of the image.
COPY detectors/__init__.py detectors/base.py detectors/tfidf_lr.py ./detectors/

# Only the TF-IDF vectorizer and Logistic Regression model.
COPY saved_models/tfidf_vectorizer.joblib saved_models/logistic_regression.joblib ./saved_models/

RUN useradd -m -u 1000 user \
    && chown -R user:user /app

USER user

EXPOSE 8501

CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", \
     "--server.port=8501", \
     "--server.headless=true"]
