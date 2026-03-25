import os
import shutil
import data as d
from collections import Counter
import numpy as np
from tqdm import tqdm
import stat


def clean(dir_name, file_types):

    def remove_file_safe(file_path):
        try:
            os.remove(file_path)
        except PermissionError:
            os.chmod(file_path, stat.S_IWRITE)
            os.remove(file_path)

    def remove_dir_safe(dir_path):
        if os.path.exists(dir_path) and not os.listdir(dir_path):
            shutil.rmtree(dir_path, onexc=lambda func, path, excinfo: os.chmod(path, stat.S_IWRITE) or func(path))



    for root, dirs, files in os.walk(dir_name, topdown=False):
        for f in files:
            if not os.path.splitext(f)[1] in file_types:
                file_path = os.path.join(root, f)
                remove_file_safe(file_path)

        for d in dirs:
            dir_path = os.path.join(root, d)
            remove_dir_safe(dir_path)

    print(f"Cleaning complete. Kept files with extensions: {file_types}")


def count_file_types(dir_name):
    total_files = 0
    total_file_types = Counter()
    repo_file_counts = []
    repo_names = []
    repo_dir_counts = []
    repo_avg_files_per_dir = []

    # Iterate through each repo folder
    for repo_name in os.listdir(dir_name):
        path = os.path.join(dir_name, repo_name)
        if not os.path.isdir(path):
            continue 

        files, types = d.count_files_and_types(path)
        total_files += files
        total_file_types.update(types)        
        repo_file_counts.append(files)
        repo_names.append(repo_name)

        # Directories and average files per directory
        dirs = d.count_dirs(path)
        repo_dir_counts.append(dirs)
        repo_avg_files_per_dir.append(d.avg_files_per_dir(path))    

    top_20 = dict(total_file_types.most_common(20))

    print("Total files across all repos:", total_files)
    print("File type distribution across all repos:", top_20)


def main():
    file_types = {'.txt', '.png', '.jpeg', '.pdf', '.jpg'}
    base_dir = r"C:\Users\joete\Documents\Classes\CSCI-5930\ML_Project_AutoFiler\dataset_extraction\repos"
    clean(base_dir, file_types)
    count_file_types(base_dir)

if __name__ == '__main__':
    main()