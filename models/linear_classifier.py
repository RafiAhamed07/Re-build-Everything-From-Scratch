import numpy as np


def soft_max_naive(W, X, y, regu):
    loss = 0
    dw = np.zeros_like(W)
    num_of_train = X.shape[0]
    num_of_classes = W.shape[1]
    
    for i in range(num_of_train):
        scores = X[i].dot(W)
        scores -= np.max(scores)
        
        
        expo = np.exp(scores)
        
        probability = expo / np.sum(expo)
        
        loss += -np.log(probability)
        
        for j in range(num_of_classes):
            if j == y[i]:
                dw[:, j] += (probability[j] -1)*X[i]
            else:
                dw[:, j] += probability[j]*X[i]
            
        loss = loss/num_of_train
        dw = dw/num_of_train
        
        loss = loss + (regu * np.sum(W * W))
        dw = dw + (2*regu*W)
        

def softmax_vectorized(W, X, y, reg):
    loss = 0
    dw = np.zeros_like(W)
    num_of_train = X.shape[0]
    num_of_classes = W.shape[1]
    
    scores = X.dot(W)
    scores -= np.max(scores, axis=1, keepdims=True)
    
    
    expo = np.exp(scores)
        
    probability = expo / np.sum(expo, axis=1, keepdims=True)
    
    loss += -np.sum(np.log(probability[np.arange(num_of_train), y])) / num_of_train
    loss += reg* np.sum(W*W)
    
    dscores = probability
    #dscores = probs - y_one_hot is backprop in one line.
    dscores[np.arange(num_of_train), y] -= 1 
    
    dscores  = dscores/num_of_train
    
    
    dw = X.T.dot(dscores)
    dw = dw + (2* reg * W)
    
    
    return loss, dw 