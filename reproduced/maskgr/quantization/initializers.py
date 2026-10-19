from abc import abstractmethod

import torch
from torch import nn

from .distance import DistanceFunction


class ClusteringInitializer(nn.Module):
    """
    Base class for clustering initializers.
    This class provides an interface for initializing centroids for clustering algorithms.
    """

    def __init__(self, n_clusters: int, initialize_on_cpu: bool = False):
        """
        Initializes the ClusteringInitializer class.

        Args:
            n_clusters: Number of clusters to form.
            initialize_on_cpu: Whether to move the tensors to the CPU for computing the
                initialization. This is useful for large initialization buffer sizes for
                which GPU memory might be a constraint. Otherwise, it is recommended to
                keep the tensors on the GPU for faster computation.
        """
        super().__init__()
        self.n_clusters = n_clusters
        self.initialize_on_cpu = initialize_on_cpu

    @abstractmethod
    def forward(self, buffer: torch.Tensor) -> torch.Tensor:
        """
        Initialize centroids for clustering algorithms.
        Args:
            buffer: Data points of shape (batch_size, n_features)
        Returns:
            Initialized centroids of shape (n_clusters, n_features)
        """
        pass


class KMeansPlusPlusInitInitializer(ClusteringInitializer):
    """
    KMeans++ initialization for clustering algorithms.
    This class provides a method to initialize centroids using the k-means++
    algorithm, which is a smarter way to choose the initial centroids for k-means
    clustering. It helps in faster convergence and better clustering results.
    """

    def __init__(
        self,
        n_clusters: int,
        distance_function: DistanceFunction,
        initialize_on_cpu: bool = True,
    ):
        """
        Initializes the KMeansPlusPlusInitInitializer class with the specified parameters.
        Args:
            n_clusters: Number of clusters to form.
            distance_function: Function to compute distances between points.
            initialize_on_cpu: Whether to move the tensors to the CPU for computing the
                initialization.
        """
        super().__init__(n_clusters=n_clusters, initialize_on_cpu=initialize_on_cpu)
        self.distance_function = distance_function

    def forward(self, buffer: torch.Tensor) -> torch.Tensor:
        """
        Initialize centroids using k-means++ algorithm for better convergence.
        The k-means++ algorithm iteratively samples the next initial centroid by
        sampling points with probability proportional to their distance to the nearest
        existing centroid.
        Args:
            buffer: Data points of shape (batch_size, n_features)
        Returns:
            Initialized centroids of shape (n_clusters, n_features)
        """
        if self.initialize_on_cpu:
            old_device = buffer.device
            # Move the buffer to CPU for initialization
            buffer = buffer.to("cpu")

        n_samples = buffer.shape[0]
        n_features = buffer.shape[1]
        centroids = torch.zeros(
            (self.n_clusters, n_features), dtype=buffer.dtype, device=buffer.device
        )

        # Choose first centroid randomly
        first_centroid_idx = torch.randint(0, n_samples, (1,), device=buffer.device)
        centroids[0] = buffer[first_centroid_idx]

        # Choose remaining centroids
        # We cannot vectorize this part because it is inherently sequential
        # However, we only need to execute this loop once at initialization
        for i in range(1, self.n_clusters):
            # Compute distances to the nearest existing centroid
            min_distances = torch.min(self.distance_function.compute(buffer, centroids[:i]), dim=1)[
                0
            ]
            if min_distances.sum() == 0:
                # All points are already centroids, so we simply assign the remaining
                # centroids randomly
                centroids[i:] = buffer[
                    torch.randint(0, n_samples, (self.n_clusters - i,), device=buffer.device)
                ]
                break

            # Choose the next centroid with probability proportional to distance
            next_centroid_idx = torch.multinomial(min_distances, num_samples=1)

            # Assign the next centroid
            # We do not need to remove the point from buffer because the probability
            # will be zero for all future iterations
            centroids[i] = buffer[next_centroid_idx]

        if self.initialize_on_cpu:
            # Move the centroids back to the original device
            centroids = centroids.to(old_device)

        return centroids
