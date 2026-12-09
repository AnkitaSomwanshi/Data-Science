import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.preprocessing import StandardScaler

def MarvellousClassifier(DataPath):
    Border = "-"*40

    # Step 1 : Load the Dataset from CSV file

    print(Border)
    print("Step 1 : Load the Dataset from CSV file")
    print(Border)

    df = pd.read_csv(DataPath)

    print(Border)
    print("Some Entries from dataset : ")
    print(df.head())
    print(Border)

    # Step 2 : Clean the dataset

    print(Border)
    print("Step 2 : Clean the DataSet")
    print(Border)

    df.dropna(inplace=True)

    print("Shape of Dataset : ",df.shape)

    print("Totol Records : ",df.shape[0])
    print("Total columns : ",df.shape[1])

    print(Border)

    # Step 3 : Seperate Independents & Dependent Variables

    print(Border)
    print("Step 3 : Seperate Independents & Dependent Variables")
    print(Border)

    X = df.drop(columns=['Class'])
    Y = df['Class']

    print("Shape of X : ",X.shape)
    print("Shape of Y : ",Y.shape)

    print(Border)
    print("Input columns : ",X.columns.tolist())
    print("Output columns : Class")
    print(Border)

def main():

    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()