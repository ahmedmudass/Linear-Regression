import pandas as p
import matplotlib.pyplot as map
from sklearn.linear_model import LinearRegression

mydata = p.read_csv("Salary_dataset.csv")
x = mydata[["YearsExperience"]]
y = mydata["Salary"]

x = x.dropna()
y = y.loc[x.index]

model = LinearRegression()
model.fit(x,y)

print(f"m value = {model.coef_[0]:.2f}")
print(f"b value = {model.intercept_:.2f}")
 
# Prediction
experience_values = p.DataFrame([0.5, 8.5, 15], columns=["YearsExperience"])
predicted_salaries = model.predict(experience_values)

for exp, salary in zip(experience_values["YearsExperience"], predicted_salaries):
    print(f"Experience: {exp} years => Predicted Salary: {salary:.2f}")