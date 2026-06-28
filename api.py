import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

df = pd.read_csv('train.csv')
df = df.drop(columns=['Name', 'Ticket', 'Cabin', 'PassengerId'])
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['is_male'] = np.where(df['Sex'] == 'male', 1, 0)
df = df.drop(columns=['Sex'])
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'is_male', 'Embarked_Q', 'Embarked_S']
X = df[features]
y = df['Survived']

model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)
print("Модель обучена и готова к работе!")



app = FastAPI(title="Titanic Survival Predictor")

class PassengerData(BaseModel):
    Pclass: int
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    is_male: int
    Embarked_Q: int
    Embarked_S: int

@app.post("/predict")
def predict_survival(passenger: PassengerData):
    input_data = pd.DataFrame([[
        passenger.Pclass,
        passenger.Age,
        passenger.SibSp,
        passenger.Parch,
        passenger.Fare,
        passenger.is_male,
        passenger.Embarked_Q,
        passenger.Embarked_S
    ]], columns=features)

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        return {"prediction": "Выжил 🟢", "probability": "Вы бы спаслись на Титанике!"}
    else:
        return {"prediction": "Погиб 🔴", "probability": "Увы, шансы были невелики..."}

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)