from fastapi import FastAPI
import  joblib
from pydantic import  BaseModel
import  uvicorn


diabet_app = FastAPI(title='Diabet Predict AI30')


model = joblib.load('diabet_model_pkl')
scaler = joblib.load('diabet_scaler_pkl')

class DiabetData(BaseModel):
    Pregnancies:int
    Glucose:int
    BloodPressure:int
    SkinThickness:int
    Insulin:int
    BMI:float
    DiabetesPedigreeFunction:float
    Age:int

@diabet_app.post('/predict_diabet',response_model=dict)
async  def predict_diabet(data: DiabetData):
    new_data = data.dict()
    features = list(new_data.values())
    scaled_data = scaler.transform([features])
    predict = int(model.predict(scaled_data)[0])
    return {'prediction':predict}

if __name__ == '__main__':
    uvicorn.run(diabet_app,host='127.0.0.1',port=8000)