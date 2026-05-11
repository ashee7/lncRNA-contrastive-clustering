import torch
import numpy as np
import pandas as pd

TESTPATH = 'HepG2_contrastive/unique-sweep-9/refined_embeddings_test.pt'
TRAINPATH = 'HepG2_contrastive/unique-sweep-9/refined_embeddings_train.pt'
VALPATH = 'HepG2_contrastive/unique-sweep-9/refined_embeddings_val.pt'
SAVEPATH = 'HepG2_contrastive/unique-sweep-9/refined_embeddings_all.csv'

testdata = torch.load(TESTPATH)
traindata = torch.load(TRAINPATH)
valdata = torch.load(VALPATH)

def load_emb(data):
    ids = data["ids"]
    embeddings = data["refined"]

    assert len(ids) == len(embeddings), "Mismatch between ids and embeddings!"

    # Convert list-of-tensors → numpy array
    embedding_matrix = np.array([
        [x.item() if isinstance(x, torch.Tensor) else float(x) for x in emb]
        for emb in embeddings
    ])

    # Create dataframe
    df = pd.DataFrame(
        embedding_matrix,
        columns=[f"{i}" for i in range(embedding_matrix.shape[1])]
    )

    # Insert transcript IDs as first column
    df.insert(0, "transcript_id", ids)
    # print(df.shape)

    return df

df = pd.concat([load_emb(testdata),load_emb(traindata),load_emb(valdata)])
# print(df.shape)
# print(df.head())

df.to_csv(SAVEPATH,index = False)