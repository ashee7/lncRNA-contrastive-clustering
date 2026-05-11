#!/bin/sh
#SBATCH -o logs/train_%j.out   
#SBATCH -e logs/train_%j.err
#SBATCH -p cqls_gpu

python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/kmeans_out --sil_metric cosine --algo kmeans --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/dbscan_out --sil_metric cosine --algo dbscan --params "metric=cosine" --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/bisecting_kmeans_out --sil_metric cosine --algo bisecting_kmeans --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/gmm_out --sil_metric cosine --algo gmm --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/optics_out --sil_metric cosine --algo optics --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/spectral_out --sil_metric cosine --algo spectral --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/agglomerative_out --sil_metric cosine --algo agglomerative --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/ward_out --sil_metric cosine --algo ward --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/meanshift_out --sil_metric cosine --algo meanshift --sweep --no_standardize
python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/birch_out --sil_metric cosine --algo birch --sweep --no_standardize
# python scripts/scripts/clustering_suite/cluster_suite.py --features_csv contrastive_out2/refined_embeddings_all.csv --outdir contrastive_out2/clustering/affinity_propagation_out --sil_metric cosine --algo affinity_propagation --sweep --no_standardize
