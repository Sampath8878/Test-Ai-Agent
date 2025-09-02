# server.py
import joblib, json, pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from pathlib import Path

ARTIFACTS = Path("artifacts")
MODEL_PATH = ARTIFACTS / "model.joblib"
META_PATH = ARTIFACTS / "model_meta.json"

# Load model
model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)

features = meta["features"]

app = FastAPI()
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("form.html", {"request": request, "prediction": None})

@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    form = await request.form()
    data = {k: v for k, v in form.items()}

    # Convert numeric field
    if "Vehicle Monthly Distance Km" in data:
        data["Vehicle Monthly Distance Km"] = float(data["Vehicle Monthly Distance Km"])

    X = pd.DataFrame([data])
    y_pred = model.predict(X)[0]

    return templates.TemplateResponse("form.html", {
        "request": request,
        "prediction": round(float(y_pred), 2),
        "form_data": form  # 👈 Pass back form values
    })
