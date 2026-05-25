import numpy as np
from typing import Any, Optional

class LogisticRegression:
    def __init__(self, X:np.ndarray, y: np.ndarray) -> None:
        self.X = X
        self.y = y
        #self.step = 0
        self.predicted: Optional[np.ndarray] | None = None 
        self.beta: Optional[np.ndarray] | None = None
        self.learning_rate = 0.01

    def transform_x(self):
        one_col = np.ones((self.X.shape[0], 1))
        return np.hstack((one_col, self.X))
    
    def make_beta(self):
        x_transformed = self.transform_x()
        self.beta = np.zeros(x_transformed.shape[1])

    def sigmoid(self, x : np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-x))
    
    def predict_proba(self):
        x_transformed = self.transform_x()
        z = x_transformed @ self.beta
        self.predicted = self.sigmoid(z)
        return self.predicted
    
    def cross_entropy_loss(self) -> float: #I think it will return a int it should maybe.
        first_term = (1/len(self.y))
        second_term = np.sum(self.y*np.log(self.predicted) + (1 - self.y)*(np.log(1-self.predicted))) #This doesn't look right
        p = -(first_term * second_term)
        p_clip = np.clip(p, 1e-10, 1e10)
        return p_clip

    def gradient(self):
        x_transformed = self.transform_x()
        frac = 1/len(self.y)
        third_term = (self.predicted - self.y)

        return frac * x_transformed.T @ third_term
    
    def training(self):
        self.make_beta()
        print(f"Initial Beta: {self.beta}")

        if self.beta is None:
            raise ValueError("Beta is not initialized. Call make_beta() before training.")

        for i in range(1000):
            probs = self.predict_proba()
            loss = self.cross_entropy_loss()
            print(f"Iteration {i+1}, Loss: {loss}")
            print(f"At iteration {i+1}, Beta: {self.beta}")
            grad = self.gradient()
            self.beta = self.beta - self.learning_rate * grad
            

