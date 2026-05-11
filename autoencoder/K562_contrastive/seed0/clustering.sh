
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/kmeans_out --algo kmeans --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/dbscan_out --algo dbscan --params "metric=cosine" --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/bisecting_kmeans_out --algo bisecting_kmeans --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/gmm_out --algo gmm --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/optics_out --algo optics --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/spectral_out --algo spectral --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/agglomerative_out --algo agglomerative --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/ward_out --algo ward --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/meanshift_out --algo meanshift --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/birch_out --algo birch --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out1/refined_embeddings_all.csv --outdir contrastive_out1/clustering/affinity_propagation_out --algo affinity_propagation --sweep --no_standardize
