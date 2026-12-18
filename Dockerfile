# Docker image for the diabetes prediction API
FROM python:3.12-slim

WORKDIR /app

# install libraries first so docker can cache this step
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# copy the app code and the trained model
COPY app/ app/
COPY models/model.pkl models/model.pkl

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
