# Implementation-of-Decision-Tree-Regressor-Model-for-Predicting-the-Salary-of-the-Employee

## AIM:
To write a program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm:

1. Import the required libraries and load the Salary dataset from the CSV file.
2. Preprocess the dataset by encoding the Position column and select the input features and target variable.
3. Split the dataset into training and testing sets, then train the Decision Tree Regressor model.
4. Predict the salary, evaluate the model using MSE, RMSE, and R² score, and predict the salary for a given position and level.


## Program:
```
import pandas as pd
df=pd.read_csv("C:/Users/acer/Downloads/Salary (1).csv")
df.head()

df.info()

df.isnull().sum()

from sklearn.preprocessing import LabelEncoder
le=LabelEncoder()
df["Position"]=le.fit_transform(df["Position"])
print(df.head())

x=df[["Position","Level"]]
y=df["Salary"]

from sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=2)

from sklearn.tree import DecisionTreeRegressor
dt=DecisionTreeRegressor()

dt.fit(x_train,y_train)
y_pred=dt.predict(x_test)
print("Name: B Surya Prakash")
print("Reg No: 212224230281")
print(y_pred)

from sklearn import metrics

mse=metrics.mean_squared_error(y_test,y_pred)
mse

import numpy as np

rmse=np.sqrt(mse)
rmse

r2=metrics.r2_score(y_test,y_pred)
r2

dt.predict([[5,6]])

```

## Output:
<img width="737" height="401" alt="image" src="https://github.com/user-attachments/assets/556cbc8b-1a82-4a5a-94eb-5cad06854d07" />



## Result:
Thus the program to implement the Decision Tree Regressor Model for Predicting the Salary of the Employee is written and verified using python programming.
