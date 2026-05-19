import numpy as np

class LinearRegression:
    """
    This will be a simple linear regression implementation using the Least Squares Method.
    Now I need to find and estimate the coefficients for the linear regression model.
    """
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.beta_1 = None
        self.beta_0 = None

    def fit(self):
        y_mean = np.mean(self.y)
        x_mean = np.mean(self.X)

        self.beta_1 = np.sum((self.X - x_mean) * (self.y - y_mean)) / np.sum((self.X - x_mean) ** 2)
        self.beta_0 = y_mean - self.beta_1 * x_mean

    def predict(self):
        return self.beta_0 + self.beta_1 * self.X
    
    def mean_squared_error(self):
        n = len(self.y)
        y_hat = self.predict()

        summed = np.sum((self.y - y_hat) ** 2)

        return (1/n) * summed

    def resduial(self):
        return self.y - self.predict()
    
    def redsduial_standard_error(self):
        rss = np.sum(self.resduial() ** 2)
        return np.sqrt(rss / (len(self.y ) - 2))
    
