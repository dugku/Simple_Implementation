import numpy as np
from linear_regression import LinearRegression
def main():
    "First let's create some synthetic data for our linear regression model."
    #np.random.seed(0) #Do I need this?

    X = 2 * np.random.rand(100, 1) #100 random points between 0 and 2
    y = 4 + 3 * X + np.random.randn(100, 1) #Linear relation with some noise

    model = LinearRegression(X, y)
    model.fit()
    MSE = model.mean_squared_error()
    RSS = model.resduial()
    RSE = model.redsduial_standard_error()
    print(f"The MSE is: {MSE}, and trhe RSS is: {RSS}, and the RSE is {RSE}")
if __name__ == "__main__":
    main()