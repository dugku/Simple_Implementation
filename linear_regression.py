import numpy as np
from typing import Any, Optional
from numpy.typing import NDArray
class BaseMetrics():
    def __init__(self, X, y):
        self.X = X
        self.y = y.reshape(-1, 1) if y.ndim == 1 else y
        self.final = []
        self.tolerance = 1e-15

    def predict(self, X_input: Optional[NDArray[np.float64]] = None)-> NDArray[np.float64]:
        if X_input is None:
            X_input = self.X 
        raise NotImplementedError
    
    def rss(self, X_val=None, y_val=None):
        X_mat = self.X if X_val is None else X_val
        y_mat = self.y if y_val is None else (y_val.reshape(-1, 1) if y_val.ndim == 1 else y_val)
        return np.sum((y_mat - self.predict(X_mat)) ** 2)

    def tss(self, y_val=None):
        y_mat = self.y if y_val is None else (y_val.reshape(-1, 1) if y_val.ndim == 1 else y_val)
        return np.sum((y_mat - np.mean(y_mat)) ** 2)

    def r_squared(self, X_val=None, y_val=None):
        return 1 - (self.rss(X_val, y_val) / self.tss(y_val))
    
    def RSE(self, X_val=None, y_val=None):
        rss = self.rss(X_val, y_val)
        n = len(self.y) if y_val is None else len(y_val)
        return np.sqrt((1/(n - 2)) * rss)
    
    def f_statistic(self, X_val=None, y_val=None):
        rss = self.rss(X_val, y_val)
        tss = self.tss(y_val)
        p = self.X.shape[1] if X_val is None else X_val.shape[1]
        n = len(self.y) if y_val is None else len(y_val)
        return ((tss - rss) / p) / (rss / (n - p - 1))

    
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
        # Allow an optional input to match BaseMetrics.predict signature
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
    
class MultipleLinearRegression(BaseMetrics):
    def __init__(self, X, y):
        super().__init__(X, y)

    def transform_x(self, X_matrix):
        """Adds an intercept column to any incoming matrix."""
        one_col = np.ones((X_matrix.shape[0], 1))
        return np.hstack((one_col, X_matrix))

    def fit(self):
        #Need to fix self.x so it doesn't change the original X

        one_col = np.ones((self.X.shape[0], 1))
        X_copy = self.X.copy()
        X_copy = np.hstack((one_col, X_copy))

        u, sig, v = np.linalg.svd(X_copy, full_matrices=False)
        peuso = np.zeros_like(sig)
        for i in range(len(sig)):
            if sig[i] > self.tolerance:
                peuso[i] = 1/sig[i]
        peuso_dial = np.diag(peuso)

        self.final = v.T @ peuso_dial @ u.T @ self.y

    def predict(self, X_input: Optional[NDArray[np.float64]] = None)-> NDArray[np.float64]:
        if X_input is None:
            X_input = self.X
        X_input = self.transform_x(X_input)
        return X_input @ self.final
    
class PolynomialRegression(BaseMetrics):
    def __init__(self, X, y, degree = 3):
        super().__init__(X, y)
        self.degree = degree

    def transformed_x(self, X_input):
        columns = [np.ones((X_input.shape[0], 1))]
        for d in range(1, self.degree + 1):
            columns.append(X_input ** d)
        return np.hstack(columns)
    
    def fit(self):
        X_poly = self.transformed_x(self.X) # Uses the clean matrix generator
        u, sig, vt = np.linalg.svd(X_poly, full_matrices=False)
        
        peuso = np.zeros_like(sig)
        for i in range(len(sig)):
            if sig[i] > self.tolerance:
                peuso[i] = 1/sig[i]
        peuso_diag = np.diag(peuso)
        print("y shape:", self.y.shape)
        self.final = vt.T @ peuso_diag @ u.T @ self.y

    def predict(self, X_input: Optional[NDArray[np.float64]] = None)-> NDArray[np.float64]:
        if X_input is None:
            X_input = self.X
        X_poly = self.transformed_x(X_input)
        return X_poly @ self.final
