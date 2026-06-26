import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn

# ==========================================
# 1. ЧАСТЬ: ОБЫЧНЫЙ ML (То, что ты уже умеешь)
# ==========================================

# Загружаем и чистим данные (твой вчерашний код)
df = pd.read_csv('train.csv')
df = df.drop(columns=['Name', 'Ticket', 'Cabin', 'PassengerId'])
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
df['is_male'] = np.where(df['Sex'] == 'male', 1, 0)
df = df.drop(columns=['Sex'])
df = pd.get_dummies(df, columns=['Embarked'], drop_first=True)

# Формируем X и y
features = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 'is_male', 'Embarked_Q', 'Embarked_S']
X = df[features]
y = df['Survived']

# ОБУЧАЕМ МОДЕЛЬ НА ВСЕХ ДАННЫХ (без test_size!)
model = DecisionTreeClassifier(random_state=42)
model.fit(X, y)
print("Модель обучена и готова к работе!")


# ==========================================
# 2. ЧАСТЬ: FASTAPI (Магия веб-сервиса)
# ==========================================

# Создаем приложение
app = FastAPI(title="Titanic Survival Predictor")

# Создаем "охранника" (Схему данных). 
# Он проверит, что пользователь прислал правильные данные в правильном формате.
class PassengerData(BaseModel):
    Pclass: int
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    is_male: int
    Embarked_Q: int
    Embarked_S: int

# Создаем endpoint (конечную точку), к которой будут обращаться люди
@app.post("/predict")
def predict_survival(passenger: PassengerData):
    # 1. Превращаем данные от пользователя в DataFrame для Пандаса
    # ВАЖНО: строго в том же порядке колонок, на котором учили модель!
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

    # 2. Просим модель сделать предсказание (выдаст массив [0] или [1])
    prediction = model.predict(input_data)[0]

    # 3. Возвращаем красивый ответ
    if prediction == 1:
        return {"prediction": "Выжил 🟢", "probability": "Вы бы спаслись на Титанике!"}
    else:
        return {"prediction": "Погиб 🔴", "probability": "Увы, шансы были невелики..."}

# Запускаем сервер
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)