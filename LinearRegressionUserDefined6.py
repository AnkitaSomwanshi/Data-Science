import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def MarvellousPredictor():

    # Load the data

    X =[1,2,3,4,5]
    Y =[3,4,2,4,5]

    print("Values of independent variables X : ",X)
    print("Values of dependent variables Y : ",Y)

    sum_X = 0
    sum_Y = 0

    for i in range(len(X)):
        sum_X = sum_X + X[i]
        sum_Y = sum_Y + Y[i]

    mean_X = sum_X / len(X)
    mean_Y = sum_Y / len(Y)

    print("mean_X is : ",mean_X)
    print("mean_Y is : ",mean_Y)

    n = len(X)  # 5

    numerator = 0
    denomerator = 0

    # m = Sum(X-Xbar)* (Y-Ybar)/Sum(X-Xbar)**2    m is also called as coefficient of regression
    # Calculate Slope i.e m

    for i in range(n):
        numerator = numerator+ ((X[i]-mean_X)*(Y[i]-mean_Y))
        denomerator = denomerator+((X[i]-mean_X)**2)

    M = numerator / denomerator

    print("Slope of line i.e m : ",M)

    # Y = mx + c 
    # C = Y - mx
    # C = Ymean - m*Xmean

    C =  mean_Y - M * mean_X

    print("Y Intercept i.e C : ",C)

    x = np.linspace(1,6,n)

    y = C + M * x

    plt.plot(x,y,color = 'g', label ="Regression Line")
    plt.scatter(X,Y,color = 'r',label = "Scatter Plot")
    plt.xlabel("X : Independent Variables")
    plt.ylabel("Y : Dependent Variables")
    plt.legend()
    plt.show()


def main():
    MarvellousPredictor()

if __name__ == "__main__":
    main()