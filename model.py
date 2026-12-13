"""
Neural Networks From Scratch: Forward and Backward

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - numerical_gradient
import numpy as np
def numerical_gradient(f, x, eps=1e-5):
    # TODO: Estimate the gradient of scalar f w.r.t. array x via central finite differences
    x = np.asarray(x,dtype=float)
    grad = np.zeros_like(x, dtype=float)

    for index in np.ndindex(x.shape):
        old_val = x[index]

        x[index] = old_val + eps
        f_plus = f(x)
        
        x[index]= old_val - eps
        f_minus = f(x)

        x[index] = old_val
        grad[index] = (f_plus - f_minus) / (2 * eps)

    return grad
    
    pass

# Step 2 - gradient_check
def gradient_check(analytic_grad, numeric_grad, tol=1e-5):
    # TODO: Return max relative error between analytic and numeric gradients.
    a = np.asarray(analytic_grad, dtype=float)
    n = np.asarray(numeric_grad, dtype=float)

    num = np.abs(a-n)
    denom = np.maximum(np.maximum(np.abs(a),np.abs(n)), tol)

    return float(np.max(num/denom))
    pass

# Step 3 - make_dense
import numpy as np
def make_dense(in_dim, out_dim, weight_init_fn):
    """Create a fully connected layer.

    Inputs:
      in_dim: int, input feature size
      out_dim: int, output feature size
      weight_init_fn: callable(in_dim, out_dim) -> (W, b)

    Returns layer dict with keys:
      params: {'W': (in_dim, out_dim), 'b': (out_dim,)}
      forward(x) -> (y, cache) with y shape (batch, out_dim)
      backward(dout, cache) -> (dx, grads) with grads {'W', 'b'}
        Analytic dx/dW/db must match numerical_gradient via gradient_check.
    """
    # TODO: your approach here
    W,b = weight_init_fn(in_dim,out_dim)
    params = {
      "W": np.asarray(W, dtype=float),
      "b": np.asarray(b, dtype=float),
    }
    def forward(x):
      x = np.asarray(x,dtype=float)
      y = x @ params["W"] + params["b"]
      cache = x
      return y,cache

    def backward(dout, cache):
      dout = np.asarray(dout, dtype=float)
      x = cache

      dx = dout @ params["W"].T
      dw = x.T @ dout
      db = np.sum(dout, axis=0)

      return dx, {"W": dw, "b":db}

    return { 
      "params":params,
      "forward": forward,
      "backward": backward,
    }
    pass

# Step 4 - make_activation (not yet solved)
# TODO: implement

# Step 5 - initialize_weights (not yet solved)
# TODO: implement

# Step 6 - make_loss (not yet solved)
# TODO: implement

# Step 7 - make_sequential (not yet solved)
# TODO: implement

# Step 8 - forward_backward (not yet solved)
# TODO: implement

# Step 9 - make_optimizer (not yet solved)
# TODO: implement

# Step 10 - train_step (not yet solved)
# TODO: implement

# Step 11 - train (not yet solved)
# TODO: implement

# Step 12 - design_network (not yet solved)
# TODO: implement

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

