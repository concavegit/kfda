"""Module kfda"""
import warnings
from scipy.sparse.linalg import eigsh
from scipy.sparse import eye
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.metrics import pairwise_kernels
from sklearn.neighbors import NearestCentroid
from sklearn.utils.multiclass import unique_labels
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.preprocessing import OneHotEncoder
import numpy as np


class Kfda(BaseEstimator, ClassifierMixin, TransformerMixin):
    """Kernel Fisher Discriminant Analysis classifier.

    Each class is represented by a centroid using projections in a
    Hilbert space.

    See https://arxiv.org/abs/1906.09436 for mathematical details.

    Parameters
    ----------
    n_components : int the amount of Fisher directions to use.
        This is limited by the amount of classes minus one.
        See the paper for further discussion of this limit.

    kernel : str, ['linear', 'poly', 'sigmoid', 'rbf','laplacian', 'chi2']
        The kernel to use.
        Use **kwds to pass arguments to these functions.
        See
        https://scikit-learn.org/stable/modules/metrics.html#polynomial-kernel
        for more details.

    robustness_offset : float
        The small value to add along the diagonal of N to gurantee
        valid fisher directions.
        Set this to 0 to disable the feature. Default: 1e-8.

    **kwds : parameters to pass to the kernel function.

    Attributes
    ----------
    centroids_ : array_like of shape (n_classes, n_samples) that
        represent the class centroids.

    classes_ : array of shape (n_classes,)
        The unique class labels

    weights_ : array of shape (n_components, n_samples) that
        represent the fisher components.

    clf_ : The internal NearestCentroid classifier used in prediction.
    """
    def __init__(self, n_components=2, kernel='linear', robustness_offset=1e-8,
                 **kwds):
        self.kernel = kernel
        self.n_components = n_components
        self.kwds = kwds
        self.robustness_offset = robustness_offset

        if kernel is None:
            self.kernel = 'linear'

    def fit(self, X, y):
        X, y = check_X_y(X, y)
        self.classes_ = unique_labels(y)
        
        # Check if n_components is valid
        max_components = min(self.classes_.size - 1, X.shape[0] - 1)
        if self.n_components > max_components:
            warnings.warn(
                f"n_components > min(classes_.size - 1, n_samples - 1). "
                f"Only the first {max_components} components will be valid."
            )
            self.n_components_ = max_components
        else:
            self.n_components_ = self.n_components
            
        self.X_ = X
        self.y_ = y

        # Use sparse_output=False for explicit dense output
        y_onehot = OneHotEncoder(sparse_output=False).fit_transform(
            self.y_[:, np.newaxis])

        K = pairwise_kernels(
            X, X, metric=self.kernel, **self.kwds)

        # Calculate class means with proper broadcasting
        y_onehot_sums = y_onehot.T.sum(axis=1, keepdims=True)
        m_classes = y_onehot.T @ K / np.maximum(y_onehot_sums, 1e-10)  # Avoid division by zero
        
        indices = (y_onehot @ np.arange(self.classes_.size)).astype('i')
        N = K @ (K - m_classes[indices])

        # Use numpy's eye function for dense matrices
        N += np.eye(self.y_.size) * self.robustness_offset

        # Fix the broadcasting issue
        m_classes_centered = m_classes - K.mean(axis=0)
        M = m_classes_centered.T @ m_classes_centered

        # Add small regularization to M for numerical stability
        M += np.eye(M.shape[0]) * self.robustness_offset

        # Handle edge case where n_components is too large
        k = min(self.n_components_, M.shape[0] - 1)
        if k < 1:
            k = 1  # Ensure at least one component
        
        # Use explicit parameter names for eigsh
        w, self.weights_ = eigsh(M, k=k, M=N, which='LM')

        # Compute centers
        self.centroids_ = m_classes @ self.weights_
        
        # Add small jitter to centroids to ensure they're distinct
        if self.centroids_.shape[0] > 1:
            std_dev = np.std(self.centroids_, axis=0)
            if np.any(std_dev < 1e-6):
                self.centroids_ += np.random.normal(0, 1e-4, size=self.centroids_.shape)
        
        return self

    def transform(self, X):
        check_is_fitted(self, ['weights_', 'centroids_'])
        X = check_array(X)
        return pairwise_kernels(
            X, self.X_, metric=self.kernel, **self.kwds
        ) @ self.weights_

    def predict(self, X):
        check_is_fitted(self, ['weights_', 'centroids_'])
        X = check_array(X)
        projected_points = self.transform(X)
        
        # Use our own nearest centroid prediction instead of NearestCentroid
        distances = pairwise_distances(projected_points, self.centroids_)
        return self.classes_[np.argmin(distances, axis=1)]

    def fit_additional(self, X, y):
        check_is_fitted(self, ['weights_', 'centroids_'])
        X, y = check_X_y(X, y)

        new_classes = np.unique(y)
        projections = self.transform(X)
        
        y_onehot = OneHotEncoder(sparse_output=False).fit_transform(
            y[:, np.newaxis])
        y_onehot_sums = y_onehot.T.sum(axis=1, keepdims=True)
        new_centroids = y_onehot.T @ projections / np.maximum(y_onehot_sums, 1e-10)

        self.classes_ = np.concatenate([self.classes_, new_classes])
        self.centroids_ = np.concatenate([self.centroids_, new_centroids])
        
        return self
