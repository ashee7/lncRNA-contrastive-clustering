# 🧬 Self-Supervised Contrastive Learning for lncRNA Categorization
 
> A deep learning framework for discovering biologically meaningful organization in long non-coding RNAs (lncRNAs) using self-supervised contrastive learning, RNA foundation models, and unsupervised clustering.
 
This project explores whether transcript embeddings learned from RNA language models naturally capture **regulatory grammar** and **functional similarity** between lncRNAs — even without explicit functional labels.
 
---
 
## 📖 Overview
 
Long non-coding RNAs (lncRNAs) play critical roles in transcriptional regulation, RNA processing, chromatin remodeling, and cellular organization. However, most lncRNAs remain functionally unannotated due to:
 
- Weak sequence conservation
- Sparse experimental characterization
- Complex RNA–protein interaction patterns
- Lack of robust classification systems
This project reframes lncRNA categorization as a **representation learning problem**.
 
Using transcript embeddings from a pretrained RNA foundation model combined with RNA-binding protein (RBP) interaction features, we apply:
 
- Self-supervised contrastive learning
- Latent space refinement
- Unsupervised clustering
- Network-based RBP analysis
...to uncover biologically meaningful transcript organization.
 
---
 
## ✨ Key Features
 
- 🔬 RNA representation learning using **RiNALMo**
- 🧪 Multi-RBP prediction with **RBPStack**
- 🎯 Self-supervised contrastive learning using transcript gene identity as weak supervision
- 🔵 Unsupervised clustering using **Affinity Propagation**
- 🕸️ RBP co-occurrence network analysis
- 📍 Positional RBP binding similarity using **Jaccard similarity**
- 🔁 Cross-cell-line comparison between **HepG2** and **K562**
- 📊 Visualization of embedding geometry and transcript clusters
---
 
## 🔄 Project Pipeline
 
```
RNA Sequences
      │
      ▼
RiNALMo Embeddings
      │
      ▼
RBPStack Feature Extraction
      │
      ▼
Transcript Embeddings (512D)
      │
      ▼
Contrastive Learning Refinement
      │
      ▼
Refined Embedding Space
      │
      ▼
Affinity Propagation Clustering
      │
      ├── Transcript Clusters
      ├── RBP Regulatory Programs
      └── Localization Analysis
```
 
---
 
## 🧫 Biological Motivation
 
Traditional lncRNA classification approaches rely heavily on:
 
- Genomic context
- Handcrafted sequence features
- Supervised labels
These approaches often fail to capture the **regulatory grammar** of lncRNAs.
 
Instead, this work models lncRNAs through:
 
- RNA-binding protein interaction patterns
- Positional co-binding relationships
- Latent embedding geometry
- Functional similarity in representation space
> **Hypothesis:** Transcripts occupying nearby regions in embedding space are likely to share similar regulatory behavior and biological function.
 
---
 
## 📦 Dataset & Sources
 
| Source | Description |
|--------|-------------|
| **GENCODE v45** | Transcript annotations (RNA sequences) |
| **ENCODE eCLIP** | RBP binding data for HepG2 and K562 cell lines |
| **Subcellular fractionation RNA-seq** | Nuclear, cytosolic, membrane, and insoluble localization data |
 
---
 
## 🏗️ Model Architecture
 
### Backbone Model
- **RiNALMo** — RNA foundation model
### Downstream Feature Extractor: RBPStack
- ByteNet-style dilated convolutions
- Transformer encoder
- Multi-RBP prediction head
### Contrastive Learning
 
**Positive pairs:** Isoforms belonging to the same gene
 
**Objective:**
- Pull biologically related transcripts closer
- Push unrelated transcripts apart
**Loss:** Supervised Contrastive Loss (SupCon)
 
### Clustering Strategy
 
Refined embeddings are clustered using **Affinity Propagation** — no predefined cluster count required.
 
Cluster quality evaluated using:
- Silhouette Score
- Adjusted Rand Index (ARI)
---
 
## 📊 Results
 
### Contrastive Learning Improves Embedding Geometry
 
After refinement:
- ✅ Reduced noisy transcript similarity
- ✅ Improved separation of unrelated transcripts
- ✅ Stronger local neighborhood structure
### Clustering Performance
 
| Cell Line | Transcripts | Clusters | Silhouette Score | ARI  |
|-----------|-------------|----------|-----------------|------|
| K562      | 5,671       | 413      | 0.4773          | 0.82 |
| HepG2     | 6,057       | 426      | 0.4072          | 0.84 |
 
### Biological Findings
 
The discovered transcript clusters recover:
- RBP regulatory modules
- RNA processing programs
- Localization-specific transcript groups
- Conserved RNA interaction architecture
The framework also identifies:
- Conserved RBP co-binding networks
- Positionally similar RBP modules
- Cross-cell-line regulatory structure
---
 
## 🛠️ Technologies Used
 
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![wandb](https://img.shields.io/badge/Weights_&_Biases-FFBE00?style=flat&logo=weightsandbiases&logoColor=black)
 
- **Deep Learning:** PyTorch
- **Data:** NumPy, Pandas
- **ML:** Scikit-learn
- **Graph Analysis:** NetworkX, Leiden Community Detection
- **Sequence Alignment:** MMseqs2
- **Experiment Tracking:** Weights & Biases (wandb)
- **Visualization:** Matplotlib, Seaborn
---
 
## 📁 Repository Structure
 
```
.
├── data/
├── notebooks/
├── scripts/
├── models/
├── results/
├── figures/
├── clustering/
├── contrastive_learning/
├── rbp_network_analysis/
└── README.md
```
 
---
 
## 🔬 Research Contributions
 
This work demonstrates that:
 
1. **Self-supervised learning** can recover biologically meaningful organization in lncRNAs
2. **Embedding geometry** encodes regulatory structure
3. **Functional transcript relationships** can emerge without curated labels
4. **RNA foundation models** can be adapted for systems-level genomics analysis
The framework provides a scalable strategy for:
- Functional lncRNA discovery
- Transcript organization
- Regulatory module identification
- RNA systems biology
---
 
## 🎓 Thesis
 
**Title:** Self-Supervised Contrastive Learning Method for Robust Categorization of Long Noncoding RNAs
 
*Master of Science in Artificial Intelligence*
Oregon State University
 
---
 
## 📄 Citation
 
If you use this work, please cite:
 
```bibtex
@mastersthesis{mahajan2026lncrna,
  title={Self-Supervised Contrastive Learning Method for Robust Categorization of Long Noncoding RNAs},
  author={Mahajan, Ashee},
  year={2026},
  school={Oregon State University}
}
```
 
---
 
## 👤 Author
 
**Ashee Mahajan**
