import numpy as np

def grad_check(W, X, y, loss_func, regu = 0.0, h=1e-5):
    _, grad = loss_func(W, X, y, regu)
    
    grad_numerical = np.zeros_like(W)
    
    it = np.nditer(W, flags=['multi_index'], op_flags=['readwrite'])
    while not it.finished:
        idx = it.multi_index
        old_val = W[idx]
        
        W[idx] = old_val + h
        fxph, _ = loss_func(W, X, y, regu)
        
        W[idx] = old_val - h
        fxmh, _ = loss_func(W, X, y, regu)
        
        
        W[idx] = old_val
        grad_numerical[idx] = (fxph - fxmh)/ (2*h)
        
        it.iternext()
    
    rel_error = np.max(np.abs(grad - grad_numerical) /
                       np.maximum(1e-8, np.abs(grad) + np.abs(grad_numerical)))
    print("Relative error:", rel_error)
    