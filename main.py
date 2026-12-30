from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
from sklearn.linear_model import LinearRegression

app = FastAPI(title="Medical Insurance Cost Predictor API")

# Allow frontend on GitHub Pages / Vercel to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load & train model on startup
url = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
df = pd.read_csv(url).drop_duplicates().copy()
df["smoker_num"] = df["smoker"].map({"yes": 1, "no": 0})
df["sex_num"] = df["sex"].map({"male": 1, "female": 0})

features = ["age", "bmi", "children", "smoker_num", "sex_num"]
model = LinearRegression().fit(df[features], df["charges"])

class InsuranceInput(BaseModel):
    age: int
    bmi: float
    children: int
    smoker_num: int  # 1 = yes, 0 = no
    sex_num: int     # 1 = male, 0 = female

@app.get("/")
def home():
    return {"status": "online", "model": "Multiple Linear Regression - Medical Insurance"}

@app.post("/predict")
def predict(data: InsuranceInput):
    row = pd.DataFrame([data.model_dump()])
    pred = float(model.predict(row)[0])
    return {"predicted_charges_usd": round(max(pred, 0.0), 2)}
