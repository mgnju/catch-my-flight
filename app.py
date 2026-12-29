import joblib
import pandas as pd
from datetime import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI()
THRESHOLD = 0.30
model = joblib.load("model.joblib")

# reading the known values
encoder = model[0].named_transformers_["onehotencoder"]
AIRLINES, _, ORIGINS, DESTS = [set(values) for values in encoder.categories_]

# the request shape
class Flight(BaseModel):
    airline: str
    origin: str
    dest: str
    departure: time       # scheduled local time, e.g. "20:10"
    distance: int = Field(gt=0)         # miles
    planned_minutes: int = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(flight: Flight):
    airline = flight.airline.upper()
    origin = flight.origin.upper()
    dest = flight.dest.upper()
    
    if airline not in AIRLINES:
        raise HTTPException(status_code=422, detail=f"Unknown airline: {flight.airline}")
    if origin not in ORIGINS:
        raise HTTPException(status_code=422, detail=f"Unknown origin: {flight.origin}")
    if dest not in DESTS:
        raise HTTPException(status_code=422, detail=f"Unknown destination: {flight.dest}")
    
    row = pd.DataFrame([{"Reporting_Airline": airline, 
                       "dep_hour": flight.departure.hour, 
                       "Origin": origin, 
                       "Dest": dest,
                       "Distance": flight.distance, 
                       "CRSElapsedTime": flight.planned_minutes,
                       }])
        
    probability = float(model.predict_proba(row)[0, 1])
    high_risk = probability >= THRESHOLD
    return{"probability":probability, "high_risk":high_risk}