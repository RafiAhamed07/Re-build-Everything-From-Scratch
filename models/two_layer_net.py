import numpy as np


class TwoLayerNet:
    def __init__(self, input_size, hidden_layer_size, output_size):
        self.params = {}
        self.params["W1"] = np.random.randn(input_size, hidden_layer_size) * np.sqrt(2.0 / input_size)
        self.params["b1"] = np.zeros(hidden_layer_size)
        self.params["W2"] = np.random.randn(hidden_layer_size, output_size) * np.sqrt(2.0 / hidden_layer_size)
        self.params["b2"] = np.zeros(output_size)
    
    def relu(self, X):
        return np.maximum(0, X)
        
    
    def loss(self, X, y=None, regu=0.0):
        loss = 0
        W1, b1 = self.params['W1'], self.params['b1']
        W2, b2 = self.params['W2'], self.params['b2']
        
        #forward
        z1 = X.dot(W1) + b1
        a1 = self.relu(z1)
        scores = a1.dot(W2) + b2
        
        
        if y is None:
            return scores
        
        
        # Softmax
        scores -= np.max(scores, axis=1, keepdims=True)
        expo = np.exp(scores)
            
        probability = expo / np.sum(expo, axis=1, keepdims=True)
        
        N = X.shape[0]
        loss += -np.sum(np.log(probability[np.arange(N), y])) / N
        loss += regu* (np.sum(W1*W1) + np.sum(W2*W2))
        
        
        
        # Backpass
        grads = {}
        dscores = probability.copy()
        dscores[np.arange(N), y] -= 1 
        dscores  = dscores/N
        
        grads['W2'] = a1.T.dot(dscores) + 2*regu*W2
        grads['b2'] = np.sum(dscores, axis=0)
        
        da1 = dscores.dot(W2.T)
        dz1 = da1
        dz1 = da1 * (z1 > 0)
        
        grads['W1'] = X.T.dot(dz1) + 2*regu*W1
        grads['b1'] = np.sum(dz1, axis=0)
        
        
        return loss, grads
        
        
        
             
        
    
        
