#!/bin/sh
#SBATCH -o logs/train_%j.out   
#SBATCH -e logs/train_%j.err
#SBATCH -p cqls_gpu

python scripts/scripts/clustering_suite/cluster_suite.py   --features_csv HepG2_contrastive/seed42/refined_embeddings_all.csv   --outdir HepG2_contrastive/seed42/clustering/affinity_propagation_out --algo affinity_propagation --sweep 