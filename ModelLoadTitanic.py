import pandas as pd
import joblib

def LoadModel(Filename):
    model = joblib.load(Filename)
    print("Model Loaded Sucessfully")
    print(model.feature_names_in_)
    return model

def PredictPassenger(model):
    print("Enter the information")

    PClass = int(input("Enter PClass (1/2/3)"))
    Sex =  int(input("Enter Sex : (0-M/1-F)"))
    Age = int(input("Enter Age :"))
    sibsp = int(input("Enter sibsp :"))
    Parch = int(input("Enter Parch :"))
    Fare = int(input("Enter Fare :"))
    Embarked = int(input("Enter Embarked : (0/1/2)"))

    passenger = pd.DataFrame([{
        "Pclass" : PClass,
        "Sex" : Sex,
        "Age" : Age,
        "Sibsp" : sibsp,
        "Parch" : Parch,
        "Fare" : Fare,
        "Embarked_1.0" : 1 if Embarked == 1 else 0,
        "Embarked_2.0" : 1 if Embarked == 2 else 0,
    }])

    passenger = passenger[model.feature_names_in_]

    result = model.predict(passenger)

    print(result)

def main():

    model = LoadModel("MarvellousTitanic.pkl")

    PredictPassenger(model)

if __name__ == "__main__":
    main()