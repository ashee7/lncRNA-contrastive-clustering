from consensus_clustering import ConsensusMatrixClustering
import numpy as np
import pandas as pd

df = pd.read_csv('merged_clustering/HepG2_merged.csv', index_col=0)
clusterings = df.values.T  # transpose so rows are runs
names = df.index.tolist()

cc = ConsensusMatrixClustering(stability_threshold=0.65)
cc.fit(clusterings, item_names=names)

dfnew = cc.to_dataframe()
print(dfnew)

# Build pairwise stability matrix using names from the fitted model
names = cc.result_.metadata['item_names']

matrix = cc.consensus_matrix_.copy()
matrix[matrix == 0] = np.nan
np.fill_diagonal(matrix, np.nan)

df_pairs = pd.DataFrame(matrix, index=names, columns=names)
print(df_pairs)
df_pairs.to_csv("merged_clustering/pairwise_stability.csv")