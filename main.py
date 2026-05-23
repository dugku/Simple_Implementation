import numpy as np
from linear_regression import LinearRegression, MultipleLinearRegression, PolynomialRegression
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression as linear


def main():
    #Make RANDOM REGRESSION DATA AHHHHH
    X, y, _= make_regression(n_samples=1000, n_features=7, noise=13, random_state=42, coef=True)

    #I would like to do a test and train split, then see which ones does better mine or sklearn's
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    #Now we will fit the data to both models and see how they do
    my_linear = MultipleLinearRegression(X_train, y_train)
    my_linear.fit()
    my_predictions = my_linear.predict(X_test)

    sklearn_linear = linear()
    sklearn_linear.fit(X_train, y_train)
    sklearn_predictions = sklearn_linear.predict(X_test)

    #Now do the stats, 
    my_linear.r_squared(X_test, y_test)
    sklearn_r_squared = sklearn_linear.score(X_test, y_test)

    print(f"My R-squared: {my_linear.r_squared(X_test, y_test)}")
    print(f"Sklearn R-squared: {sklearn_r_squared}")
if __name__ == "__main__":
    main()