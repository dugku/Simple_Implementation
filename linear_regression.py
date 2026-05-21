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
    
    def tss(self):
        return np.sum((self.y - np.mean(self.y)) ** 2)
    
    def r_squared(self):
        ts = self.tss()
        rs = np.sum(self.resduial() ** 2)
        return 1 - (rs/ts)
    
class MultipleLinearRegression():
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.final = []

    def fit(self):
        #Need to fix self.x so it doesn't change the original X
        one_col = np.ones((self.X.shape[0], 1))
        X_copy = self.X.copy()
        X_copy = np.hstack((one_col, X_copy))

        x_ones_t = X_copy.T

        first = np.linalg.inv(x_ones_t @ X_copy)
        second = first @ x_ones_t
        self.final = second @ self.y

    def predict(self):
        #Need to add a column of ones to X for the intercept term
        one_col = np.ones((self.X.shape[0], 1))
        X_copy = self.X.copy()
        X_copy = np.hstack((one_col, X_copy))
        return X_copy @ self.final

    def rss(self):
        return np.sum((self.y - self.predict()) ** 2)

    def RSE(self):
        n = len(self.y)
        p = self.X.shape[1]
        fraction =  1 / (n - p - 1)
        return np.sqrt(fraction * self.rss())
    
    def tss(self):
        return np.sum((self.y - np.mean(self.y)) ** 2)
    
    def r_squared(self):
        return 1 - (self.rss() / self.tss())
    
    def f_statistic(self):
        p = self.X.shape[1]
        n = len(self.y)
        return (self.tss() - self.rss() / p) / (self.rss() / (n - p - 1))