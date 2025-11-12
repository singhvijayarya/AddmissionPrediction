import pandas as pd
admission =pd.read_csv("https://github.com/ybifoundation/Dataset/raw/main/Admission%20Chance.csv")
print(admission.head())
print(admission.info())
print(admission.describe())
print(admission.columns)
y = admission['Chance of Admit ']
X = admission.drop(['Serial No','Chance of Admit '],axis=1)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y, train_size=0.7, random_state=2529)



# check shape of train and test sample
X_train.shape, X_test.shape, y_train.shape, y_test.shape

# Step 5 : select model
from sklearn.linear_model import LinearRegression
model = LinearRegression()


# Step 6 : train or fit model
print(model.fit(X_train,y_train))

print(model.intercept_)


print(model.coef_)


# Step 7 : predict model
y_pred = model.predict(X_test)



print(y_pred)


# Step 8 : model accuracy
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error
     

print(mean_absolute_error(y_test,y_pred))
     

print(mean_absolute_percentage_error(y_test,y_pred))
     

print(mean_squared_error(y_test,y_pred))
     