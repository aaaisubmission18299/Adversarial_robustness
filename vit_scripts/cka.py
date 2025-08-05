# FILE: cka.py
# A standard, widely-used implementation of Centered Kernel Alignment (CKA)

import numpy as np

def gram_linear(x):
    """Compute Gram (kernel) matrix for a linear kernel."""
    return x @ x.T

def center_gram(gram, unbiased=False):
    """Center a Gram matrix."""
    if not np.allclose(gram, gram.T):
        # Note: Depending on the use case, you might not want to enforce this.
        # For our purpose, the Gram matrix from a linear kernel will be symmetric.
        pass
        
    gram = gram.copy()
    
    if unbiased:
        n = gram.shape[0]
        if n <= 1:
            return np.zeros_like(gram)
        # Remove diagonal entries
        gram.flat[::n + 1] = 0
        means = np.sum(gram, axis=0) / (n - 1)
        means -= np.sum(means) / (2 * (n - 1))
        gram -= means[:, None]
        gram -= means[None, :]
        gram.flat[::n + 1] = 0
    else:
        means = np.mean(gram, axis=0, keepdims=True)
        gram -= means
        gram -= means.T
        gram += np.mean(means)

    return gram

def cka(gram_x, gram_y, debiased=False):
    """Compute CKA similarity between two Gram matrices."""
    gram_x = center_gram(gram_x, unbiased=debiased)
    gram_y = center_gram(gram_y, unbiased=debiased)

    # CKA is the squared HSIC normalized by the product of variances.
    # HSIC is the Frobenius inner product of the centered Gram matrices.
    scaled_hsic = (gram_x.ravel() @ gram_y.ravel())

    norm_x = np.linalg.norm(gram_x)
    norm_y = np.linalg.norm(gram_y)
    
    # Handle potential division by zero
    if norm_x == 0 or norm_y == 0:
        return 0.0
        
    return scaled_hsic / (norm_x * norm_y)