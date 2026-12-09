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

    # Step 4 : Split the dataset for training and testing 
    
    print(Border)
    print("Step 4 : Split the dataset for training and testing")
    print(Border)

    X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.5,random_state=42,stratify=Y)

    print(Border)
    print("Details of Training & Testing Data")
    print("Shape of X_train : ",X_train.shape)
    print("Shape of X_test : ",X_test.shape)
    print("Shape of Y_train : ",Y_train.shape)
    print("Shape of Y_test : ",Y_test.shape)
    print(Border)

    # Step 5 : Feature Scaling

    print(Border)
    print("Step 5 : Feature Scaling")
    print(Border)

    scalar = StandardScaler()
    X_train_scaled = scalar.fit_transform(X_train)
    X_test_scaled = scalar.fit_transform(X_test)

    print("Feature Scaling done")
    print(Border)

    # Step 6 : HyperParameter tuning

    print(Border)
    print("Step 6 : HyperParameter tuning")
    print(Border)

    accuracy_scores = []
    k_values = range(1,21)

    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model = model.fit(X_train_scaled,Y_train)
        Y_Pred = model.predict(X_test_scaled)
        accuracy = accuracy_score(Y_test,Y_Pred)
        accuracy_scores.append(accuracy)

    print("Accuracy Report : ")
    for no in accuracy_scores:
        print(no)


    print(Border)

      # Step 7 : Graphical Representaion
    
    print(Border)
    print("Step 7 : Graphical Representaion")
    print(Border)

    plt.figure(figsize=(8,5))
    plt.plot(k_values,accuracy_scores,marker="o")
    plt.title("K values vs Accuracy")
    plt.xlabel("Value of K")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.xticks(list(k_values))
    plt.show()

    print(Border)

def main():

    MarvellousClassifier("WinePredictor.csv")

if __name__ == "__main__":
    main()