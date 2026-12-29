# Small synthetic check of the existing softmax implementation; no external dataset.
import numpy as np
from softmax import softmax, softmax_loss, softmax_grad
from optimizer import optimizer

rng = np.random.default_rng(42)
x = np.vstack([rng.normal(size=(2, 24)), np.ones((1, 24))])
c = np.eye(3)[rng.integers(0, 3, size=x.shape[1])]
w = rng.normal(scale=0.1, size=(x.shape[0], c.shape[1]))
p = softmax(w, x)
assert np.allclose(p.sum(axis=1), 1.0)
d = rng.normal(size=w.shape)
d /= np.linalg.norm(d)
eps = 1e-5
numerical = (softmax_loss(w + eps * d, x, c) - softmax_loss(w - eps * d, x, c)) / (2 * eps)
analytic = np.sum(softmax_grad(w, x, c) * d)
assert np.isclose(numerical, analytic, atol=1e-6)
for method in ('sgd', 'momentum', 'adam'):
    result = optimizer(grad_fn=softmax_grad, params=w.copy(), X=x, Y=c,
                       lr=0.05, batch_size=8, epochs=12, method=method, seed=42)
    assert np.all(np.isfinite(result))
    assert softmax_loss(result, x, c) < softmax_loss(w, x, c)
print('Softmax normalization, gradient check and optimizer smoke checks passed.')
