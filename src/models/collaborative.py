import numpy as np
from scipy import sparse
from scipy.sparse.linalg import svds
import pickle

class ALSModel:
    """SVD-based collaborative filtering model."""
    
    def __init__(self, factors=100):
        """Set up model with specified number of latent factors."""
        if not isinstance(factors, (int, np.integer)) or factors < 1:
            raise ValueError("factors must be a positive integer")
        self.factors = int(factors)
        self.user_factors = None
        self.item_factors = None
        self.global_mean = None
        self.interaction_matrix = None
        
    def fit(self, interaction_matrix):
        """Train model using SVD on the interaction matrix."""
        # Handle input matrix format
        if isinstance(interaction_matrix, sparse.spmatrix):
            matrix = interaction_matrix.copy()
        else:
            matrix = sparse.csr_matrix(interaction_matrix)
        
        # Save for later use
        self.interaction_matrix = matrix
        
        # scipy's svds requires 0 < k < min(shape): with the default
        # factors=100, fitting any matrix with a dimension <= 100 used
        # to raise ValueError. Clamp k to what the matrix supports.
        if min(matrix.shape) < 2:
            raise ValueError(
                "interaction matrix needs at least 2 users and 2 items "
                f"for SVD, got shape {matrix.shape}"
            )
        k = min(self.factors, min(matrix.shape) - 1)

        # Get global mean of non-zero values (0.0 if there are none,
        # instead of a divide-by-zero warning from the sparse mean)
        if matrix.nnz:
            self.global_mean = float(matrix[matrix.nonzero()].mean())
        else:
            self.global_mean = 0.0

        # Center the data
        matrix_centered = matrix.copy()
        nonzero_mask = matrix_centered.nonzero()
        matrix_centered[nonzero_mask] = matrix_centered[nonzero_mask] - self.global_mean

        # Run SVD
        u, s, vt = svds(matrix_centered, k=k)
        
        # Build factors with the decomposition results
        s_diag = np.diag(s)
        self.user_factors = np.dot(u, np.sqrt(s_diag))
        self.item_factors = np.dot(np.sqrt(s_diag), vt).T
        
        return self
    
    def predict(self, user_idx, item_idx):
        """Predict rating for a user-item pair."""
        if self.user_factors is None:
            return self.global_mean
        
        # Simple dot product of latent factors + global mean
        prediction = np.dot(self.user_factors[user_idx], self.item_factors[item_idx].T)
        prediction += self.global_mean
        
        return prediction
    
    def recommend(self, user_idx, n=10, exclude_seen=True):
        """Get top-N recommendations for a user."""
        if self.user_factors is None or n <= 0:
            # n=0 used to return every item: argsort(scores)[-0:]
            # is the whole array, not an empty slice.
            return []

        # Get this user's latent factors
        user_vector = self.user_factors[user_idx]

        # Score all items
        scores = np.dot(user_vector, self.item_factors.T) + self.global_mean

        # Don't recommend items they've already seen. The matrix is
        # None for models loaded from pickles saved before it was
        # persisted; then seen items simply cannot be excluded.
        if exclude_seen and self.interaction_matrix is not None:
            seen_mask = self.interaction_matrix[user_idx].toarray().flatten() > 0
            scores[seen_mask] = -np.inf

        # Find top items, dropping excluded (-inf) ones instead of
        # padding the list with seen items when n exceeds the number
        # of unseen items.
        top_indices = np.argsort(scores)[::-1]
        top_indices = [idx for idx in top_indices
                       if np.isfinite(scores[idx])][:n]
        return [(idx, scores[idx]) for idx in top_indices]
    
    def save(self, filepath):
        """Save model to disk."""
        with open(filepath, 'wb') as f:
            pickle.dump({
                'user_factors': self.user_factors,
                'item_factors': self.item_factors,
                'global_mean': self.global_mean,
                'factors': self.factors,
                # Needed by recommend(exclude_seen=True): without it a
                # loaded model crashed with AttributeError.
                'interaction_matrix': self.interaction_matrix
            }, f)
    
    @classmethod
    def load(cls, filepath):
        """Load model from disk."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        model = cls(factors=data['factors'])
        model.user_factors = data['user_factors']
        model.item_factors = data['item_factors']
        model.global_mean = data['global_mean']
        # .get: pickles saved before this field existed still load.
        model.interaction_matrix = data.get('interaction_matrix')
        return model