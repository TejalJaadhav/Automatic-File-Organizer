# === imports ===
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# === Function for Meta ===
def MetaModel(embeddings: np.array, file_names: np.array, original_file_names: np.array, n_clusters=2, threshold=None, compute_distances=True):
    
    """
    Arguments:
    - embeddings: array of file embeddings
    - file_names: list of file_names corresponding to the embeddings
    - original_file_names: list of the original file names corresponding to the embeddings
    - n_clusters: number of clusters to merge to. Use threshold to override
    - threshold: clusters until a threshold instead of n_clusters
    - compute_distances: set to True to be able to get distances after clustering
    """

    assert len(embeddings) == len(file_names) #make sure file_name matches embeddings size
    print(embeddings, '\n', file_names)

    # === variables ===
    embeddings_to_filename = {k: v for k, v in zip([i for i in range(len(embeddings))], file_names)} #map the embedding indexes to file names
    n_clusters = n_clusters if threshold == None else None #end by cluster if no threshold
    for idx in range(len(file_names)): file_names[idx] = [file_names[idx]] #convert each file name to a list (easier later)
    original_filenames = file_names

    # === initialize clusterer ===
    clusterer = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average",
        compute_full_tree="auto",
        distance_threshold=threshold,
        compute_distances=compute_distances
    )

    # === clustering results ===
    clusterer.fit(X=embeddings)
    merge_order = clusterer.children_

    # === merge history ===
    merge_history = {}
    for idx, step in enumerate(merge_order):
        file_names.append(file_names[step[0]] + file_names[step[1]]) #add merged files as a new list
        merge_history[idx+1] = (file_names[step[0]], file_names[step[1]])

    # === map cluster ids to filenames ===
    cluster_results = {k: [] for k in range(len(clusterer.labels_))}
    for idx, cluster in enumerate(clusterer.labels_):
        cluster_results[cluster].append(original_filenames[idx])

    # === build dendrogram ===
    children, distances, n_samples = clusterer.children_, clusterer.distances_, len(clusterer.labels_)
    counts = np.arange(2, n_samples + 1)
    linkage_matrix = list(np.column_stack([children, distances, counts]).astype(float))

    dendrogram(linkage_matrix)
    plt.title("Dendrogram")
    plt.xlabel("Sample Index (or file ID)")
    plt.ylabel("Distance")
    plt.show()
    plt.close()

    # === Analytics ===
    print(f"\nMerge History:")
    for row in merge_history.items(): print(row)

    print(f"\nClusters and Members:")
    for row in cluster_results.items(): 
        if row[1] == []: continue
        print(row)

    print(f"\nID to File Names:")
    for row in embeddings_to_filename.items(): print(row)

    print(f"\nLinkage Matrix:")
    print(linkage_matrix)


    return linkage_matrix, original_file_names
    

