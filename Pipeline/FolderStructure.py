import os
import shutil
from scipy.cluster.hierarchy import fcluster

import os
import shutil

def linkage_to_nested_folders(Z, file_paths, output_dir):
    """
    Z: linkage matrix (n-1 x 4)
    file_paths: list of original file paths (length n)
    output_dir: root output directory
    """

    n = len(file_paths)
    os.makedirs(output_dir, exist_ok=True)

    # Map each cluster index -> its directory path
    cluster_dirs = {}

    # Initialize leaves (original files)
    print(len(file_paths))
    for i, filepath in enumerate(file_paths):
        cluster_dirs[i] = filepath

    # Process merges in order
    for merge_idx, (c1, c2, dist, size) in enumerate(Z):
        c1 = int(c1)
        c2 = int(c2)

        new_cluster_id = n + merge_idx
        new_dir = os.path.join(output_dir, f"Merge_{new_cluster_id}")
        os.makedirs(new_dir, exist_ok=True)

        # Move or copy children into this merge folder
        for child in [c1, c2]:
            src = cluster_dirs[child]

            # move subtree
            dest = os.path.join(new_dir, os.path.basename(src))
            shutil.move(src, dest)

        cluster_dirs[new_cluster_id] = new_dir

    print("Full dendrogram folder structure created.")



def create_paths(file_names):
    base_dir = r"output_folder_here"
    paths = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file in file_names:
                path = os.path.join(root, file)
                paths.append(path)

    return paths
