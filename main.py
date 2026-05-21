import numpy as np
from linear_regression import LinearRegression, MultipleLinearRegression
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
    r_squared = model.r_squared()
    print(f"The MSE is: {MSE}, and trhe RSS is: {RSS}, and the RSE is {RSE}, R^2 {r_squared}")

    # need to make dumy data for multiple linear regression
    X_multi = np.random.rand(100, 4) #100 random points with 4 features
    y_multi = 5 + 2 * X_multi[:, 0] + 3 * X_multi[:, 1] + 4 * X_multi[:, 2] + 5 * X_multi[:, 3] + np.random.randn(100) #Linear relation with some noise

    multi_model = MultipleLinearRegression(X_multi, y_multi)
    multi_model.fit()
    print(f"Multiple Linear Regression - RSE: {multi_model.RSE()}, R^2: {multi_model.r_squared()}, RSS: {multi_model.rss()}, TSS: {multi_model.tss()} F-statistic: {multi_model.f_statistic()}")
if __name__ == "__main__":
    main()