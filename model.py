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

# Step 4 - make_activation
import numpy as np
def make_activation(kind='relu'):
    """Create a genuinely nonlinear elementwise activation layer.

    Args:
        kind: str nonlinearity name. Default 'relu' must implement ReLU
              (zero negatives, pass non-negatives). Other kinds optional.

    Returns:
        Layer dict with:
          forward(x) -> (y, cache)
            x, y: np.ndarray shape (batch, dim)
          backward(dout, cache) -> (dx, {})
            dout, dx: np.ndarray shape (batch, dim)
            param grad dict is always empty (no learnable params)

    Must be elementwise and non-affine; analytic dx must match
    numerical_gradient / gradient_check.
    """
    # TODO: your approach here
    kind = kind.lower()
    if kind == "relu":
      def forward(x):
        x = np.asarray(x, dtype=float)
        mask = x>0
        y = np.where(mask,x,0.0)
        return y,mask

      def backward(dout,cache):
        dout = np.asarray(dout)
        mask = cache
        dx = dout * mask

        return dx,{}

    elif kind =="tanh":
      def forward(x):
        x = np.asarray(x, dtype=float)
        y = np.tanh(x)
        return y,y

      def backward(dout, cache):
        dout = np.asarray(dout, dtype=float)
        y = cache
        dx = dout * (1.0 - y**2)
        
        return y,{}
    
    elif kind == "sigmoid":
      def forward(x):
        x = np.asarray(x, dtype=float)
        y = np.where(
          x >= 0,
          1.0/(1.0+ np.exp(-x)),
          np.exp(x)/(1.0+ np.exp(x)),
        )
        return y,y

      def backward(dout,cache):
        dout = np.asarray(dout, dtype=float)
        y=cache
        dx = dout * y * (1.0 - y)
        return dx,{}
    else:
      raise ValueError(f"Unsupported activation kind: {kind}")

    return{
      "params":{},
      "forward": forward,
      "backward": backward,
    }

    pass

# Step 5 - initialize_weights
import numpy as np
def initialize_weights(in_dim, out_dim, scheme='he'):
    """Return (W, b) for a dense layer.

    Inputs:
      in_dim: int fan-in
      out_dim: int fan-out
      scheme: str initialization family (default 'he')

    Returns:
      W: np.ndarray shape (in_dim, out_dim), finite, symmetry-breaking,
         scale stable with depth (fan-in dependent)
      b: np.ndarray shape (out_dim,), near zero
    """
    # TODO: your approach here
    in_dim = int(np.prod(in_dim)) if isinstance(in_dim, (tuple, list, np.ndarray)) else int(in_dim)
    out_dim = int(np.prod(out_dim)) if isinstance(out_dim, (tuple, list, np.ndarray)) else int(out_dim)
    scheme = scheme.lower()

    if scheme in ("he","kaiming"):
      std =np.sqrt(2.0 / in_dim)
    elif scheme in ("xavier","glorot"):
      std =np.sqrt(2.0/(in_dim,out_dim))
    elif scheme == "lecun":
      std = np.sqrt(1.0/in_dim)
    else:
      raise ValueError(f"Unsupported scheme: {scheme}")

    W = np.random.randn(in_dim,out_dim)*std
    b = np.zeros(out_dim,dtype=float)

    return W,b
    pass

# Step 6 - make_loss
def make_loss(kind='cross_entropy'):
    """Return a classification loss_fn(logits, labels) -> (loss, d_logits).

    Inputs to loss_fn:
      logits: (batch, C) float array of raw class scores
      labels: (batch,) int array of class indices in [0, C)
    Outputs:
      loss: Python float, mean scalar loss over the batch (finite)
      d_logits: (batch, C) gradient of loss w.r.t. logits (finite)
    Must pass gradient_check, be minimized by confident correct predictions,
    and stay finite under saturated logits.
    """
    # TODO: your approach here
    pass
    kind = kind.lower()
    if kind != "cross_entropy":
        raise ValueError(f"Unsupported loss kind: {kind}")

    def loss_fn(logits, labels):
        logits = np.asarray(logits, dtype=float)
        labels = np.asarray(labels, dtype=int)
        batch_size = logits.shape[0]

        shifted = logits - np.max(logits, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
        log_probs = shifted - log_sum_exp

        rows = np.arange(batch_size)
        loss = -np.mean(log_probs[rows, labels])

        probs = np.exp(log_probs)
        d_logits = probs
        d_logits[rows, labels] -= 1.0
        d_logits /= batch_size

        return float(loss), d_logits

    return loss_fn

# Step 7 - make_sequential
def make_sequential(layers):
    """Compose protocol-honoring layers into one sequential model.

    Inputs:
      layers: list of layer dicts, each with
        forward(x) -> (y, cache),
        backward(dout, cache) -> (dx, grads_dict),
        params: dict of ndarrays (possibly empty).

    Returns a dict with:
      forward(x) -> (y, caches)
        y: final activation after applying every layer in order
        caches: opaque structure needed by backward
      backward(dout, caches) -> (dx, grads_list)
        dx: gradient w.r.t. the original input x
        grads_list: list of length len(layers); grads_list[i] is the
          grads_dict from layers[i] ({} for param-free layers)
      params: aggregated live view of all layer params, length len(layers),
        same order as layers (so in-place updates affect the model)
    """
    # TODO: your approach here
    layers = list(layers)
    params = [layer["params"] for layer in layers]

    def forward(x):
        out = x
        caches = []
        for layer in layers:
            out, cache = layer["forward"](out)
            caches.append(cache)
        return out, caches

    def backward(dout, caches):
        grad = dout
        grads_list = [None] * len(layers)
        for i in range(len(layers) - 1, -1, -1):
            grad, grads_dict = layers[i]["backward"](grad, caches[i])
            grads_list[i] = grads_dict
        return grad, grads_list

    return {
        "params": params,
        "forward": forward,
        "backward": backward,
    }
    pass

# Step 8 - forward_backward
def forward_backward(model, loss_fn, x, y):
    """Run one full forward-backward sweep on a batch.

    Inputs:
      model: sequential dict with 'forward', 'backward', 'params'
             model['forward'](x) -> (logits, caches)
             model['backward'](d_logits, caches) -> (dx, param_grads)
      loss_fn: callable (logits, y) -> (loss, d_logits)
      x: np.ndarray (batch, in_dim)
      y: np.ndarray (batch,) integer labels

    Returns:
      loss: float, scalar batch loss
      param_grads: nested np.ndarrays matching model['params'] layout
                   (gradients of loss w.r.t. every parameter)
    """
    # TODO: your approach here
    logits, caches = model["forward"](x)
    loss, d_logits = loss_fn(logits, y)
    _, param_grads = model["backward"](d_logits, caches)
    return float(loss), param_grads
    pass

# Step 9 - make_optimizer
def make_optimizer(params, lr=1e-2, kind='sgd'):
    """Build an optimizer that updates params in place.

    Inputs:
      params: arrays, possibly nested in lists/dicts (or dict of arrays) to optimize
      lr: float learning rate
      kind: str algorithm name (e.g. 'sgd')

    Returns:
      dict with key 'step'. step(grads) applies one in-place update
      using grads structured like params. Parameter shapes must stay
      unchanged. Repeated steps must reduce a simple convex objective
      within a modest fixed budget and keep values finite.
    """
    # TODO: your approach here
    kind = kind.lower()
    if kind != "sgd":
        raise ValueError(f"Unsupported optimizer kind: {kind}")

    def _update(p, g):
        if isinstance(p, dict):
            for key in p:
                _update(p[key], g[key])
        elif isinstance(p, (list, tuple)):
            for p_item, g_item in zip(p, g):
                _update(p_item, g_item)
        elif isinstance(p, np.ndarray):
            p -= lr * np.asarray(g, dtype=p.dtype)

    def step(grads):
        _update(params, grads)

    return {"step": step}
    pass

# Step 10 - train_step
def train_step(model, loss_fn, optimizer, x_batch, y_batch):
    """Perform one complete optimization step over a minibatch.

    Inputs:
      model: sequential model dict with 'forward', 'backward', and 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x_batch: np.ndarray of shape (B, D)
      y_batch: np.ndarray of shape (B,) integer class labels

    Returns:
      loss: float, scalar batch loss evaluated BEFORE the parameter update.
      Model parameters are updated in place; shapes unchanged and values finite.
    """
    # TODO: your approach here
    logits, caches = model["forward"](x_batch)
    loss, d_logits = loss_fn(logits, y_batch)
    _, param_grads = model["backward"](d_logits, caches)
    optimizer["step"](param_grads)
    return float(loss)
    pass

# Step 11 - train
def train(model, loss_fn, optimizer, x, y, epochs, batch_size, seed=0):
    """Run a deterministic minibatch training loop.

    Inputs:
      model: sequential model dict with 'forward', 'backward', 'params'
      loss_fn: callable (logits, y) -> (loss, d_logits)
      optimizer: dict with 'step'(grads) applying in-place parameter updates
      x: np.ndarray of shape (N, D) training features
      y: np.ndarray of shape (N,) integer class labels
      epochs: int, number of full passes over the data
      batch_size: int, minibatch size
      seed: int, RNG seed for deterministic shuffling / batching

    Returns:
      history: list[float] of length `epochs`; history[t] is the mean
      train_step loss over minibatches in epoch t.
      Model parameters are updated in place; shapes unchanged.
    """
    # TODO: your approach here
    x = np.asarray(x)
    y = np.asarray(y)
    n_samples = len(x)
    rng = np.random.default_rng(seed)
    history = []

    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        batch_losses = []

        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            loss = train_step(model, loss_fn, optimizer, x[idx], y[idx])
            batch_losses.append(loss)

        history.append(float(np.mean(batch_losses)))

    return history
    pass

# Step 12 - design_network
def design_network(input_dim, num_classes, seed=0):
    """Design and train a net that solves a nonlinear classification task.

    Inputs:
      input_dim: int, feature dimension
      num_classes: int, number of classes
      seed: int, RNG seed for reproducibility

    Returns:
      model: trained sequential model (forward/backward/params)
      metrics: dict with
        'accuracy': float >= 0.90 on an evaluation set,
        'x': np.ndarray (N, input_dim) eval features (N >= 50),
        'y': np.ndarray (N,) integer eval labels.
      The eval set (x, y) must not be linearly separable to high accuracy
      (< 0.82 for a linear classifier), and the model's true accuracy on
      it must match metrics['accuracy'] and be >= 0.90.
    """
    # TODO: your approach here
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    def make_concentric_data(n_per_class):
        xs, ys = [], []
        for c in range(num_classes):
            # Sample random directions uniformly on the unit sphere in R^input_dim
            dirs = rng.normal(size=(n_per_class, input_dim))
            norms = np.linalg.norm(dirs, axis=1, keepdims=True)
            dirs = dirs / np.maximum(norms, 1e-12)

            # Place each class on a distinct radial shell
            radius = 1.0 + 1.5 * c + rng.uniform(-0.25, 0.25, size=(n_per_class, 1))
            xs.append(dirs * radius)
            ys.append(np.full(n_per_class, c, dtype=int))

        x = np.vstack(xs)
        y = np.concatenate(ys)
        perm = rng.permutation(len(x))
        return x[perm], y[perm]

    n_per_class = max(80, int(np.ceil(240 / max(num_classes, 1))))
    x_train, y_train = make_concentric_data(n_per_class)
    x_eval, y_eval = make_concentric_data(max(30, int(np.ceil(90 / max(num_classes, 1)))))

    hidden_dim = max(64, 16 * num_classes)
    model = make_sequential([
        make_dense(input_dim, hidden_dim, initialize_weights),
        make_activation("relu"),
        make_dense(hidden_dim, hidden_dim, initialize_weights),
        make_activation("relu"),
        make_dense(hidden_dim, num_classes, initialize_weights),
    ])

    loss_fn = make_loss("cross_entropy")
    optimizer = make_optimizer(model["params"], lr=0.05, kind="sgd")

    train(
        model,
        loss_fn,
        optimizer,
        x_train,
        y_train,
        epochs=120,
        batch_size=32,
        seed=seed,
    )

    eval_logits, _ = model["forward"](x_eval)
    preds = np.argmax(eval_logits, axis=1)
    accuracy = float(np.mean(preds == y_eval))

    metrics = {
        "accuracy": accuracy,
        "x": x_eval,
        "y": y_eval,
    }
    return model, metrics
    pass

# Step 13 - improve_generalization (not yet solved)
# TODO: implement

