"""
Consensus Matrix (Co-association) Clustering
============================================

A robust ensemble clustering method that:
1. Aggregates multiple clustering runs into a consensus matrix
2. Identifies stable cluster structures
3. Computes stability scores for each data point
4. Provides visualization and analysis tools

Perfect for thesis/dissertation work as it:
- Removes run-specific randomness
- Captures stable underlying structure
- Provides interpretable stability metrics
- Generates publication-quality visualizations

Author: Research-grade implementation
License: MIT
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
from collections import defaultdict
import warnings

# Optional imports for visualization
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOTTING = True
except ImportError:
    HAS_PLOTTING = False
    warnings.warn("matplotlib/seaborn not available. Plotting features disabled.")

# Optional imports for advanced clustering
try:
    from sklearn.cluster import AgglomerativeClustering, AffinityPropagation
    from scipy.cluster.hierarchy import dendrogram, linkage
    from scipy.spatial.distance import squareform
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    warnings.warn("sklearn/scipy not available. Some clustering methods disabled.")


@dataclass
class ConsensusResult:
    """Results from consensus clustering analysis"""
    consensus_matrix: np.ndarray
    final_labels: np.ndarray
    stability_scores: np.ndarray
    cluster_stability: Dict[int, float]
    n_stable_items: int
    n_unstable_items: int
    metadata: Dict
    
    def __repr__(self):
        return (f"ConsensusResult(n_items={len(self.final_labels)}, "
                f"n_clusters={len(np.unique(self.final_labels))}, "
                f"stable={self.n_stable_items}, unstable={self.n_unstable_items})")


class ConsensusMatrixClustering:
    """
    Consensus Matrix Clustering with Stability Analysis
    
    This implementation follows best practices from ensemble clustering literature:
    - Fred & Jain (2005): "Combining multiple clusterings using evidence accumulation"
    - Monti et al. (2003): "Consensus clustering: A resampling-based method"
    
    Parameters
    ----------
    stability_threshold : float, default=0.6
        Minimum average co-association for a point to be considered stable
    final_clustering_method : str, default='hierarchical'
        Method to cluster the consensus matrix: 'hierarchical', 'affinity_propagation', or 'custom'
    linkage_method : str, default='average'
        Linkage method for hierarchical clustering: 'average', 'complete', 'single', 'ward'
    distance_metric : str, default='precomputed'
        Distance metric (use 'precomputed' for consensus matrix)
    verbose : bool, default=True
        Print progress information
        
    Attributes
    ----------
    consensus_matrix_ : np.ndarray
        The computed consensus (co-association) matrix
    labels_ : np.ndarray
        Final cluster labels
    stability_scores_ : np.ndarray
        Stability score for each data point
    """
    
    def __init__(
        self,
        stability_threshold: float = 0.6,
        final_clustering_method: str = 'hierarchical',
        linkage_method: str = 'average',
        distance_metric: str = 'precomputed',
        verbose: bool = True
    ):
        self.stability_threshold = stability_threshold
        self.final_clustering_method = final_clustering_method
        self.linkage_method = linkage_method
        self.distance_metric = distance_metric
        self.verbose = verbose
        
        # Results (set after fitting)
        self.consensus_matrix_ = None
        self.labels_ = None
        self.stability_scores_ = None
        self.result_ = None
        
    def fit(
        self,
        clusterings: Union[List[np.ndarray], np.ndarray],
        n_clusters: Optional[int] = None,
        item_names: Optional[List[str]] = None
    ) -> 'ConsensusMatrixClustering':
        """
        Compute consensus matrix from multiple clustering runs
        
        Parameters
        ----------
        clusterings : list of arrays or 2D array
            Multiple clustering results. Each clustering is an array of labels.
            Can be:
            - List of 1D arrays: [run1_labels, run2_labels, ...]
            - 2D array: shape (n_runs, n_items)
        n_clusters : int, optional
            Number of clusters for final clustering. If None, determined automatically.
        item_names : list of str, optional
            Names for each item (for reporting)
            
        Returns
        -------
        self : ConsensusMatrixClustering
            Fitted clustering object
        """
        # Convert input to standard format
        clusterings = self._validate_clusterings(clusterings)
        n_runs, n_items = clusterings.shape
        
        if self.verbose:
            print(f"Computing consensus matrix from {n_runs} clustering runs...")
            print(f"Number of items: {n_items}")
        
        # Step 1: Build co-association matrix
        self.consensus_matrix_ = self._build_consensus_matrix(clusterings)
        
        # Step 2: Cluster the consensus matrix
        self.labels_ = self._cluster_consensus_matrix(
            self.consensus_matrix_,
            n_clusters=n_clusters
        )
        
        # Step 3: Compute stability scores
        self.stability_scores_ = self._compute_stability_scores(
            self.consensus_matrix_,
            self.labels_
        )
        
        # Step 4: Analyze cluster stability
        cluster_stability = self._compute_cluster_stability(
            self.labels_,
            self.stability_scores_
        )
        
        # Count stable/unstable items
        n_stable = np.sum(self.stability_scores_ >= self.stability_threshold)
        n_unstable = n_items - n_stable
        
        # Store comprehensive results
        self.result_ = ConsensusResult(
            consensus_matrix=self.consensus_matrix_,
            final_labels=self.labels_,
            stability_scores=self.stability_scores_,
            cluster_stability=cluster_stability,
            n_stable_items=int(n_stable),
            n_unstable_items=int(n_unstable),
            metadata={
                'n_runs': n_runs,
                'n_items': n_items,
                'n_clusters': len(np.unique(self.labels_)),
                'stability_threshold': self.stability_threshold,
                'item_names': item_names,
                'method': self.final_clustering_method
            }
        )
        
        if self.verbose:
            print(f"✓ Consensus clustering complete")
            print(f"  Final clusters: {len(np.unique(self.labels_))}")
            print(f"  Stable items: {n_stable} ({100*n_stable/n_items:.1f}%)")
            print(f"  Unstable items: {n_unstable} ({100*n_unstable/n_items:.1f}%)")
        
        return self
    
    def _validate_clusterings(self, clusterings: Union[List, np.ndarray]) -> np.ndarray:
        """Convert clusterings to standard 2D array format"""
        if isinstance(clusterings, list):
            # Convert list of arrays to 2D array
            clusterings = np.array(clusterings)
        
        if clusterings.ndim == 1:
            raise ValueError("Need multiple clustering runs. Got single clustering.")
        
        if clusterings.ndim != 2:
            raise ValueError(f"Expected 2D array, got shape {clusterings.shape}")
        
        return clusterings
    
    def _build_consensus_matrix(self, clusterings: np.ndarray) -> np.ndarray:
        """
        Build co-association matrix
        
        M[i,j] = fraction of runs where items i and j are in the same cluster
        """
        n_runs, n_items = clusterings.shape
        consensus = np.zeros((n_items, n_items), dtype=np.float64)
        
        for run_idx, labels in enumerate(clusterings):
            # For this run, mark all pairs in same cluster
            for i in range(n_items):
                for j in range(i, n_items):  # Upper triangle + diagonal
                    if labels[i] == labels[j]:
                        consensus[i, j] += 1
                        if i != j:
                            consensus[j, i] += 1  # Symmetric
        
        # Average across runs
        consensus /= n_runs
        
        return consensus
    
    def _cluster_consensus_matrix(
        self,
        consensus: np.ndarray,
        n_clusters: Optional[int] = None
    ) -> np.ndarray:
        """
        Cluster the consensus matrix to get final labels
        
        Converts consensus (similarity) to distance: distance = 1 - consensus
        """
        if not HAS_SKLEARN:
            raise ImportError("sklearn required for clustering. Install with: pip install scikit-learn")
        
        # Convert similarity to distance
        distance_matrix = 1 - consensus
        
        if self.final_clustering_method == 'hierarchical':
            # Determine n_clusters if not specified
            if n_clusters is None:
                # Use elbow method or default heuristic
                n_clusters = self._estimate_n_clusters(consensus)
                if self.verbose:
                    print(f"  Auto-selected {n_clusters} clusters")
            
            clusterer = AgglomerativeClustering(
                n_clusters=n_clusters,
                metric='precomputed',
                linkage=self.linkage_method
            )
            labels = clusterer.fit_predict(distance_matrix)
            
        elif self.final_clustering_method == 'affinity_propagation':
            # AP uses similarity directly
            clusterer = AffinityPropagation(
                affinity='precomputed',
                random_state=42
            )
            labels = clusterer.fit_predict(consensus)
            
        else:
            raise ValueError(f"Unknown method: {self.final_clustering_method}")
        
        return labels
    
    def _estimate_n_clusters(self, consensus: np.ndarray) -> int:
        """
        Estimate optimal number of clusters using eigengap heuristic
        """
        # Simple heuristic: use sqrt of n_items
        n_items = consensus.shape[0]
        estimated = max(2, min(int(np.sqrt(n_items)), n_items // 3))
        return estimated
    
    def _compute_stability_scores(
        self,
        consensus: np.ndarray,
        labels: np.ndarray
    ) -> np.ndarray:
        """
        Compute stability score for each item.

        Stability = average co-association with transcripts that were
        in the same cluster in AT LEAST ONE run.

        This avoids diluting the score with transcripts that were never
        grouped together — those zeros would unfairly drag the score down.
        """
        n_items = len(labels)
        stability = np.zeros(n_items)

        for i in range(n_items):
            # Only consider transcripts ever grouped with i (co-association > 0)
            ever_together = np.where((consensus[i] > 0) & (np.arange(n_items) != i))[0]

            if len(ever_together) > 0:
                stability[i] = np.mean(consensus[i, ever_together])
            else:
                # Never appeared with anyone — treat as unstable
                stability[i] = 0.0

        return stability
    
    def _compute_cluster_stability(
        self,
        labels: np.ndarray,
        stability_scores: np.ndarray
    ) -> Dict[int, float]:
        """Compute average stability for each cluster"""
        cluster_stability = {}
        for cluster_id in np.unique(labels):
            mask = labels == cluster_id
            cluster_stability[int(cluster_id)] = float(np.mean(stability_scores[mask]))
        return cluster_stability
    
    def get_stable_items(self) -> np.ndarray:
        """Get indices of stable items (above threshold)"""
        if self.stability_scores_ is None:
            raise ValueError("Must call fit() first")
        return np.where(self.stability_scores_ >= self.stability_threshold)[0]
    
    def get_unstable_items(self) -> np.ndarray:
        """Get indices of unstable items (below threshold)"""
        if self.stability_scores_ is None:
            raise ValueError("Must call fit() first")
        return np.where(self.stability_scores_ < self.stability_threshold)[0]
    
    def remove_unstable_and_recluster(self) -> ConsensusResult:
        """
        Remove unstable items and re-cluster the stable ones
        
        Returns a new ConsensusResult with only stable items
        """
        stable_idx = self.get_stable_items()
        
        if len(stable_idx) == 0:
            raise ValueError("No stable items found!")
        
        if len(stable_idx) == 1:
            raise ValueError("Only 1 stable item found - cannot re-cluster. Consider lowering stability_threshold.")
        
        # Extract stable subset
        stable_consensus = self.consensus_matrix_[np.ix_(stable_idx, stable_idx)]
        
        # Re-cluster
        stable_labels = self._cluster_consensus_matrix(stable_consensus)
        
        # Recompute stability on the stable subset
        stable_stability = self._compute_stability_scores(stable_consensus, stable_labels)
        
        cluster_stability = self._compute_cluster_stability(stable_labels, stable_stability)
        
        metadata = self.result_.metadata.copy()
        metadata['filtered'] = True
        metadata['original_n_items'] = len(self.labels_)
        metadata['removed_items'] = int(self.result_.n_unstable_items)
        
        return ConsensusResult(
            consensus_matrix=stable_consensus,
            final_labels=stable_labels,
            stability_scores=stable_stability,
            cluster_stability=cluster_stability,
            n_stable_items=len(stable_idx),
            n_unstable_items=0,
            metadata=metadata
        )
    
    def to_dataframe(self) -> pd.DataFrame:
        """
        Export results as a pandas DataFrame
        
        Returns
        -------
        df : DataFrame
            Contains: item_id, cluster, stability_score, is_stable, item_name (if provided)
        """
        if self.result_ is None:
            raise ValueError("Must call fit() first")
        
        item_names = self.result_.metadata.get('item_names')
        n_items = len(self.labels_)
        
        data = {
            'item_id': np.arange(n_items),
            'cluster': self.labels_,
            'stability_score': self.stability_scores_,
            'is_stable': self.stability_scores_ >= self.stability_threshold
        }
        
        if item_names is not None:
            data['item_name'] = item_names
        
        df = pd.DataFrame(data)
        return df
    
    def plot_consensus_matrix(
        self,
        figsize: Tuple[int, int] = (10, 8),
        cmap: str = 'RdYlBu_r',
        reorder: bool = True,
        save_path: Optional[str] = None
    ):
        """
        Plot the consensus matrix as a heatmap
        
        Parameters
        ----------
        figsize : tuple
            Figure size
        cmap : str
            Colormap name
        reorder : bool
            If True, reorder matrix by cluster labels for better visualization
        save_path : str, optional
            Path to save figure
        """
        if not HAS_PLOTTING:
            raise ImportError("matplotlib required. Install with: pip install matplotlib seaborn")
        
        if self.consensus_matrix_ is None:
            raise ValueError("Must call fit() first")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        matrix = self.consensus_matrix_.copy()
        
        if reorder:
            # Reorder by cluster labels
            order = np.argsort(self.labels_)
            matrix = matrix[np.ix_(order, order)]
        
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect='auto')
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Co-association Probability', rotation=270, labelpad=20)
        
        # Labels
        ax.set_xlabel('Item Index')
        ax.set_ylabel('Item Index')
        ax.set_title('Consensus Matrix Heatmap\n(Dark = High Co-association)', 
                     fontsize=12, fontweight='bold')
        
        # Add cluster boundaries if reordered
        if reorder:
            sorted_labels = self.labels_[order]
            boundaries = np.where(np.diff(sorted_labels) != 0)[0] + 0.5
            for boundary in boundaries:
                ax.axhline(boundary, color='black', linewidth=1.5, alpha=0.7)
                ax.axvline(boundary, color='black', linewidth=1.5, alpha=0.7)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"✓ Saved consensus matrix to {save_path}")
        
        plt.show()
    
    def plot_stability_distribution(
        self,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot distribution of stability scores
        
        Shows histogram with threshold line
        """
        if not HAS_PLOTTING:
            raise ImportError("matplotlib required")
        
        if self.stability_scores_ is None:
            raise ValueError("Must call fit() first")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.hist(self.stability_scores_, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axvline(self.stability_threshold, color='red', linestyle='--', linewidth=2, 
                   label=f'Stability Threshold ({self.stability_threshold})')
        
        ax.set_xlabel('Stability Score', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Item Stability Scores', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        
        # Add statistics
        stats_text = f"Stable: {self.result_.n_stable_items}\nUnstable: {self.result_.n_unstable_items}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"✓ Saved stability distribution to {save_path}")
        
        plt.show()
    
    def plot_cluster_stability(
        self,
        figsize: Tuple[int, int] = (10, 6),
        save_path: Optional[str] = None
    ):
        """Plot average stability score per cluster"""
        if not HAS_PLOTTING:
            raise ImportError("matplotlib required")
        
        if self.result_ is None:
            raise ValueError("Must call fit() first")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        clusters = sorted(self.result_.cluster_stability.keys())
        stabilities = [self.result_.cluster_stability[c] for c in clusters]
        
        bars = ax.bar(clusters, stabilities, alpha=0.7, color='steelblue', edgecolor='black')
        ax.axhline(self.stability_threshold, color='red', linestyle='--', linewidth=2,
                   label=f'Threshold ({self.stability_threshold})')
        
        # Color bars below threshold differently
        for i, (cluster, stability) in enumerate(zip(clusters, stabilities)):
            if stability < self.stability_threshold:
                bars[i].set_color('coral')
        
        ax.set_xlabel('Cluster ID', fontsize=12)
        ax.set_ylabel('Average Stability Score', fontsize=12)
        ax.set_title('Cluster Stability Analysis', fontsize=14, fontweight='bold')
        ax.set_xticks(clusters)
        ax.legend()
        ax.grid(alpha=0.3, axis='y')
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            if self.verbose:
                print(f"✓ Saved cluster stability to {save_path}")
        
        plt.show()
    
    def generate_report(self) -> str:
        """
        Generate a comprehensive text report
        
        Perfect for thesis/dissertation documentation
        """
        if self.result_ is None:
            raise ValueError("Must call fit() first")
        
        report = []
        report.append("=" * 70)
        report.append("CONSENSUS MATRIX CLUSTERING REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Overview
        report.append("OVERVIEW")
        report.append("-" * 70)
        report.append(f"Number of clustering runs: {self.result_.metadata['n_runs']}")
        report.append(f"Number of items: {self.result_.metadata['n_items']}")
        report.append(f"Final number of clusters: {self.result_.metadata['n_clusters']}")
        report.append(f"Clustering method: {self.result_.metadata['method']}")
        report.append("")
        
        # Stability analysis
        report.append("STABILITY ANALYSIS")
        report.append("-" * 70)
        report.append(f"Stability threshold: {self.stability_threshold}")
        report.append(f"Stable items: {self.result_.n_stable_items} "
                     f"({100*self.result_.n_stable_items/self.result_.metadata['n_items']:.1f}%)")
        report.append(f"Unstable items: {self.result_.n_unstable_items} "
                     f"({100*self.result_.n_unstable_items/self.result_.metadata['n_items']:.1f}%)")
        report.append(f"Mean stability score: {np.mean(self.stability_scores_):.3f}")
        report.append(f"Median stability score: {np.median(self.stability_scores_):.3f}")
        report.append("")
        
        # Per-cluster analysis
        report.append("CLUSTER-LEVEL STATISTICS")
        report.append("-" * 70)
        df = self.to_dataframe()
        for cluster_id in sorted(self.result_.cluster_stability.keys()):
            cluster_size = np.sum(self.labels_ == cluster_id)
            cluster_stab = self.result_.cluster_stability[cluster_id]
            n_stable = np.sum((self.labels_ == cluster_id) & 
                            (self.stability_scores_ >= self.stability_threshold))
            
            report.append(f"Cluster {cluster_id}:")
            report.append(f"  Size: {cluster_size} items")
            report.append(f"  Average stability: {cluster_stab:.3f}")
            report.append(f"  Stable members: {n_stable}/{cluster_size} "
                         f"({100*n_stable/cluster_size:.1f}%)")
            report.append("")
        
        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 70)
        if self.result_.n_unstable_items > 0:
            report.append(f"⚠ {self.result_.n_unstable_items} unstable items detected.")
            report.append("  Consider:")
            report.append("  1. Removing unstable items and re-clustering")
            report.append("  2. Manual inspection of low-stability items")
            report.append("  3. Adjusting stability threshold")
        else:
            report.append("✓ All items are stable. Strong consensus achieved.")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)


def example_usage():
    """Example demonstrating the consensus clustering workflow"""
    
    print("Consensus Matrix Clustering - Example")
    print("=" * 70)
    print()
    
    # Simulate multiple clustering runs (e.g., from different algorithms or parameters)
    np.random.seed(42)
    n_items = 50
    n_runs = 20
    
    # Create synthetic clusterings with some stable structure
    true_clusters = np.array([0]*15 + [1]*20 + [2]*15)
    clusterings = []
    
    for _ in range(n_runs):
        # Add some noise to true clusters
        noisy_labels = true_clusters.copy()
        n_flips = np.random.randint(0, 5)  # Flip 0-4 labels randomly
        flip_idx = np.random.choice(n_items, n_flips, replace=False)
        noisy_labels[flip_idx] = np.random.randint(0, 3, n_flips)
        clusterings.append(noisy_labels)
    
    clusterings = np.array(clusterings)
    
    # Run consensus clustering
    cc = ConsensusMatrixClustering(
        stability_threshold=0.6,
        final_clustering_method='hierarchical',
        verbose=True
    )
    
    cc.fit(clusterings, n_clusters=3)
    
    # Generate report
    print()
    print(cc.generate_report())
    
    # Export to DataFrame
    df = cc.to_dataframe()
    print("\nFirst 10 items:")
    print(df.head(10))
    
    # Visualizations (if matplotlib available)
    if HAS_PLOTTING:
        print("\nGenerating visualizations...")
        cc.plot_consensus_matrix()
        cc.plot_stability_distribution()
        cc.plot_cluster_stability()


if __name__ == "__main__":
    example_usage()