import os
import numpy as np
from Pipeline.FolderStructure import linkage_to_nested_folders, create_paths
from Pipeline.BaseModels import BaseModels_Pipeline
from Pipeline.MetaModel import MetaModel
from Pipeline.file_structure_v2 import linkage_to_nested_folders_maxdepth, linkage_to_folders_cut


def load_all_dataset_files(base_dir="data"):
    """Loads ALL PDF and image files from dataset."""
    file_list = []
    for root, dirs, files in os.walk(base_dir):
        for f in files:
            if f.lower().endswith((".pdf", ".png", ".jpg", ".jpeg", ".txt")):
                file_list.append(os.path.join(root, f))
    return file_list


def main():

    # --------------------------------------------------
    # 1. LOAD DATASET FILE PATHS
    # --------------------------------------------------
    print("\n Loading dataset files...\n")
    file_paths = load_all_dataset_files()

    print(f"Found {len(file_paths)} files")
    if len(file_paths) == 0:
        print("No files found.")
        return
    
    print( "# files:",len(file_paths))


   # --------------------------------------------------
    # 2. RUN BASE MODELS (YOUR EXACT PIPELINE)
    # --------------------------------------------------
    print("Extracting embeddings...\n")

    SUBJECT_LABELS = ["Pyschology", "Computer Science", "Geology", "Business"]
    ASSIGNMENT_LABELS = ["Homework", "Notes", "Exam"]
    SUPPORTED_TYPES = ['.txt', '.png', '.jpeg', '.pdf', '.jpg']

    embeddings_array, files_read, original_file_names = BaseModels_Pipeline(
        input_folder="data",
        subject_labels=SUBJECT_LABELS,
        assignment_labels=ASSIGNMENT_LABELS,
        supported_file_types=SUPPORTED_TYPES
    )

    print(embeddings_array)
    print(files_read)


    # --------------------------------------------------
    # 3. Prepare values for MetaModel
    # --------------------------------------------------

    # file_names_array: names to display in dendrogram
    # Extract only filename, not full path

    # file_names for dendrogram: file names without folder
    file_names_array = [path.split("/")[-1] for path in files_read]

    # original_file_names MUST be FULL PATHS so we use files_read directly
    original_file_names_array = original_file_names
    print(original_file_names_array)



    # --------------------------------------------------
    # 4. Call MetaModel directly 
    # --------------------------------------------------
    print("\n Running clustering...\n")

    linkage_matrix, ordered_files = MetaModel(
        embeddings=embeddings_array,       
        file_names=file_names_array,
        original_file_names=np.array(original_file_names_array),
        n_clusters=3
    )



    # --------------------------------------------------
    # 5. Save clustered files into output folders
    # --------------------------------------------------
    print("\n Saving cluster outputs...\n")
    path_names = create_paths(file_names=original_file_names_array)
    # linkage_to_nested_folders_maxdepth(
    #     Z=linkage_matrix,
    #     file_paths=path_names,
    #     output_dir="Cluster_Results",
    #     max_depth=3
    # )
    # linkage_to_nested_folders(
    #     Z=linkage_matrix,
    #     file_paths=path_names,
    #     output_dir="Cluster_Results"
    # )
    linkage_to_folders_cut(
        Z=linkage_matrix,
        file_paths=path_names,
        output_dir="Cluster_Results",
        max_height=.02,
    )

    print("\n Pipeline Completed Successfully!\n")


if __name__ == "__main__":
    main()
