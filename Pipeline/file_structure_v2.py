import os
import shutil

class ClusterNode:
    def __init__(self, left=None, right=None, file_path=None, cluster_id=None):
        self.left = left
        self.right = right
        self.file_path = file_path
        self.cluster_id = cluster_id


def build_cluster_tree(Z, file_paths):
    """
    Build the full dendrogram tree from the linkage matrix.
    """
    n = len(file_paths)
    nodes = {}

    # Leaves
    for i, fp in enumerate(file_paths):
        nodes[i] = ClusterNode(
            file_path=fp,
            cluster_id=i
        )

    # Internal merges
    for merge_idx, (c1, c2, dist, size) in enumerate(Z):
        c1 = int(c1)
        c2 = int(c2)
        new_id = n + merge_idx

        nodes[new_id] = ClusterNode(
            left=nodes[c1],
            right=nodes[c2],
            cluster_id=new_id
        )

    return nodes[n + len(Z) - 1]  # root


def collect_leaf_files(node):
    if node.file_path is not None:
        return [node.file_path]
    return collect_leaf_files(node.left) + collect_leaf_files(node.right)


def export_tree_with_depth_cut(node, output_dir, depth, max_depth):
    """
    Writes nested folders but stops when depth == max_depth.
    Then flattens all remaining leaf files into that folder.
    """

    # If we reached the maximum folder depth ⇒ flatten subtree here
    if depth >= max_depth:
        os.makedirs(output_dir, exist_ok=True)
        for fp in collect_leaf_files(node):
            shutil.copy(fp, output_dir)
        return

    # Build a folder for this merge
    cluster_dir = os.path.join(output_dir, f"Merge_{node.cluster_id}")
    os.makedirs(cluster_dir, exist_ok=True)

    # Leaf
    if node.file_path is not None:
        shutil.copy(node.file_path, cluster_dir)
        return

    # Recurse with increased depth
    export_tree_with_depth_cut(node.left, cluster_dir, depth + 1, max_depth)
    export_tree_with_depth_cut(node.right, cluster_dir, depth + 1, max_depth)


def linkage_to_nested_folders_maxdepth(Z, file_paths, output_dir, max_depth):
    """
    Main function: build full tree, then export with depth limit.
    """

    root = build_cluster_tree(Z, file_paths)

    os.makedirs(output_dir, exist_ok=True)
    export_tree_with_depth_cut(root, output_dir, depth=0, max_depth=max_depth)

    print(f"Folder structure created with maximum depth = {max_depth}")


import os
import shutil
from scipy.cluster.hierarchy import fcluster

def linkage_to_folders_cut(Z, file_paths, output_dir, max_height):
    """
    Z           : scipy linkage matrix
    file_paths : list of original file paths
    output_dir : root output directory
    max_height : dendrogram height (distance threshold)
    """

    os.makedirs(output_dir, exist_ok=True)

    # Step 1: Cut tree at specified height
    labels = fcluster(Z, t=max_height, criterion='distance')

    # Step 2: Group files by cluster label
    clusters = {}
    for label, path in zip(labels, file_paths):
        clusters.setdefault(label, []).append(path)

    # Step 3: Create folders + copy files
    for cluster_id, files in clusters.items():
        cluster_dir = os.path.join(output_dir, f"Cluster_{cluster_id}")
        os.makedirs(cluster_dir, exist_ok=True)

        for file_path in files:
            shutil.copy(file_path, cluster_dir)

    print(f"Folder structure created with cut height = {max_height}")    