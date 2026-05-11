# SGE_Batch -c 'python scripts/04_rbp_peak_bins_jaccardIndex.py ../peak_mapping/mapped_peaks_GENCODE.v45/HepG2_peaks_list_ENCORE.non_coding.txt data_files/HepG2_ENCORE.non_coding_05.tsv data_files/04_HepG2_non_lncRNA_jaccardSimilarity.txt data_files/04_HepG2_non_lncRNA_peaks_percentileBins.tsv' -r jaccard_similarity_non_lncRNA
'''
Sort RBP peaks into 10 bins - across sequence length. and then compare them to find jaccard index similarity between RBP1 and RBP2. 
Just doing for lncRNAs. Isoforms not removed.
'''
import numpy as np
import pandas as pd
import re
import argparse
import seaborn as sns
from collections import defaultdict
from itertools import combinations

parser = argparse.ArgumentParser(description="Process peak data and compute Jaccard similarity.")
parser.add_argument("peakFile", help="Path to peak list file")
parser.add_argument("dataFile", help="Path to data file")
parser.add_argument("outputFile", help="Path to save Jaccard similarity results")
parser.add_argument("binnedDataFile", help="Path to save binned data")
args = parser.parse_args()

peakFile = args.peakFile
dataFile = args.dataFile
outputFile = args.outputFile
binnedDataFile = args.binnedDataFile


# Step 1: Read and filter peaks for transcript types
print(f"Reading peak file: {peakFile}")
peakData = {}
rbp_list = set()

with open(peakFile, 'r') as f:
    for line in f:
        fields = line.strip().split('\t')
        transcript_id, transcript_type = fields[0], fields[4]
        
        if transcript_type == 'lncRNA':
            continue
        
        if transcript_id not in peakData:
            peakData[transcript_id] = {}
        
        peaks = fields[5:]
        for peak in peaks:
            match = re.match(r"(\w+):(\d+)-(\d+):([\d.]+)", peak)
            if match:
                rbp_name, start, end, _ = match.groups()
                rbp_list.add(rbp_name)
                
                if rbp_name not in peakData[transcript_id]:
                    peakData[transcript_id][rbp_name] = []
                
                peakData[transcript_id][rbp_name].append((int(start), int(end)))

print(f"Loaded peak data for {len(peakData)} transcripts")
print(f"Found {len(rbp_list)} unique RBPs")

transcript_lengths = {}
print(f"Reading Data file: {dataFile}")

df_data = pd.read_csv(dataFile, sep='\t')
df_data = df_data[df_data['transcript_type'] != 'lncRNA']  

for _, row in df_data.iterrows():
    transcript_lengths[row['transcript_id']] = row['transcript_length']

# Step 3: Bin peaks into 10 percentile bins
bins = np.linspace(0, 1, 11)  # 10 percentile bins
bin_matrix = defaultdict(lambda: defaultdict(lambda: np.zeros(10)))
bin_matrix_binary=defaultdict(lambda: defaultdict(lambda: np.zeros(10)))
for transcript_id, rbps in peakData.items():
    if transcript_id not in transcript_lengths:
        continue
    transcript_length = transcript_lengths[transcript_id]
    
    for rbp, peaks in rbps.items():
        for start, end in peaks:
            midpoint = (start + end) / 2
            norm_pos = midpoint/transcript_length
            bin_idx=np.digitize(norm_pos,bins) - 1
            
            if 0 <= bin_idx < 10:
                bin_matrix[transcript_id][rbp][bin_idx] += 1
                bin_matrix_binary[transcript_id][rbp][bin_idx] = 1


# Step 4: Save binned data

df_binned = pd.DataFrame.from_dict({(i, j): bin_matrix[i][j] for i in bin_matrix for j in bin_matrix[i]}, orient='index')
df_binned.index = pd.MultiIndex.from_tuples(df_binned.index, names=['transcript_id', 'rbp'])

# # saving binary data. Better for getting jaccard similarity
# df_binned_binary=df_binned.clip(upper=1)

df_binned.reset_index(inplace=True)
df_binned.to_csv(binnedDataFile, sep='\t', index=False)

# df_binned_binary.reset_index(inplace=True)
# df_binned_binary.to_csv(binnedDataFileBinary, sep='\t', index=False)


df_data_filtered = df_data[['RBP_total_rbp_frequency', 'gene_name', 'transcript_id', 'transcript_length']]
df_data_isoforms_removed = df_data_filtered.sort_values(by=['gene_name', 'RBP_total_rbp_frequency', 'transcript_length'], ascending=[True, False, False]).drop_duplicates(subset=['gene_name'], keep='first')
selected_transcripts = set(df_data_isoforms_removed['transcript_id'])
df_binned_isoforms_removed = df_binned[df_binned['transcript_id'].isin(selected_transcripts)]
# save_name=f"{binnedDataFile.split('.')[0]}_isoformsRemoved.tsv"
# df_binned_isoforms_removed.to_csv(save_name, sep='\t', index=False)

print(f"Binned data saved")


# Step 5: Compute Jaccard similarity
rbp_similarity = {}
rbp_similarity_binary = {}
rbp_pairs = list(combinations(rbp_list, 2))

for rbp1, rbp2 in rbp_pairs:
    intersection = 0
    union = 0

    for transcript_id in bin_matrix_binary:
        if transcript_id in selected_transcripts:
            peaks1 = bin_matrix_binary[transcript_id][rbp1]
            peaks2 = bin_matrix_binary[transcript_id][rbp2]
            intersection += np.sum(np.minimum(peaks1, peaks2))
            union += np.sum(np.maximum(peaks1, peaks2))
        

    if union > 0:
        rbp_similarity[(rbp1, rbp2)] = intersection / union


# Step 6: Save sorted Jaccard similarity results
sorted_similarity = sorted(rbp_similarity.items(), key=lambda x: x[1], reverse=True)
file_name=f"{outputFile.split('.')[0]}_isoformsRemoved.txt"
with open(file_name, 'w') as f:
    f.write("RBP1\tRBP2\tJaccard_Similarity\n")
    for (rbp1, rbp2), score in sorted_similarity:
        f.write(f"{rbp1}\t{rbp2}\t{score:.4f}\n")


print(f"Jaccard similarity results saved to {file_name}")
