"""Check the archived layer definitions with synthetic numerical tensors."""
import torch
import numpy as np
from models.layers import M2, n1_backbone
from models.regression import fit_binomial, binomial_nll

torch.manual_seed(7)
m = M2(torch.randn(4, 64))
out = m(torch.arange(4), torch.zeros(4, 3), torch.zeros(4, 3))
assert out.shape == (4, 5) and torch.isfinite(out).all()
assert n1_backbone()(torch.zeros(2, 4, 20)).shape == (2, 48, 20)
x = np.array([[-1.], [1.]])
a = np.array([1., 3.])
b = a[::-1]
w = fit_binomial(x, a, b, 0.1)
assert abs(w[0]) < 1e-8 and w[1] > 0
assert binomial_nll(a, b, x[:, 0]*w[1]) < np.log(2)
print("Layer and numerical checks passed.")
