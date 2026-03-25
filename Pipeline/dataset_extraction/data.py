from github import Github
from github import Auth
import matplotlib.pyplot as plt
import seaborn as sns
import random
import time
from tqdm import tqdm
import os
from git import Repo
from collections import Counter
import numpy as np
import shutil
import stat

def count_files_and_types(path):
    total_files = 0
    file_types = Counter()
    for root, dirs, files in os.walk(path):
        total_files += len(files)
        for f in files:
            ext = f.split(".")[-1] if "." in f else ""
            file_types[ext] += 1
    return total_files, file_types


def search_repos(g, queries, limit=20, max_kb_size=1000000):
    repos = []
    seen_repos = set()

    while len(repos) < limit:
        query = random.choice(queries)
        print(f"Searching: {query}")
        full_query = f"{query} dataset in:readme in:description"
        search_results = g.search_repositories(query=full_query, order="desc")
        time.sleep(2)

        results_list = list(search_results[:50])
        random.shuffle(results_list)
        for repo in results_list:
            if repo.full_name in seen_repos:
                continue
            if repo.size > max_kb_size:
                continue

            langs = repo.get_languages()

            # Skip repos dominated by code
            if langs:
                top_lang_bytes = max(langs.values())
                if top_lang_bytes > 50_000:
                    continue

            seen_repos.add(repo.full_name)
            repos.append(repo)
            print(f"Found {len(repos)}/{limit}: {repo.full_name}")
            break

    return repos

def count_dirs(path):
    total_dirs = 0
    for root, dirs, files in os.walk(path):
        total_dirs += len(dirs)
    return total_dirs

def avg_files_per_dir(path):
    total_files = 0
    total_dirs = 0
    for root, dirs, files in os.walk(path):
        total_files += len(files)
        total_dirs += 1
    return total_files / total_dirs if total_dirs > 0 else 0


def remove_readonly(func, path, excinfo):
    # Make the file writable, then retry the operation
    os.chmod(path, stat.S_IWRITE)
    func(path)


def main():
    token = "lol"
    auth = Auth.Token(token)
    g = Github(auth=auth)


    # Limit the # of subjects (3 distinct)
    
    # subjects = {
    # "Biology": ["biology", "bioinformatics", "genomics"],
    # "Physics": ["physics", "quantum", "astrophysics", "computational physics"],
    # "Computer Science": ["machine learning", "data structures", "algorithms", "computer vision"]
    # }


    subjects = {
    "Scientific Documents": [
        "physics pdf",
        "machine learning paper pdf",
        "quantum mechanics notes",
        "astrophysics research paper",
        "engineering lecture notes"
    ],

    "Medical Images": [
        "x-ray image dataset",
        "mri image dataset",
        "ct scan images",
        "medical imaging dataset",
        "radiology images"
    ],

    "Finance & Legal Text": [
        "financial report pdf",
        "stock market analysis report",
        "economic policy document",
        "legal contract text",
        "court case document pdf"
    ]
    }


    success = 0
    target = 10
    all_queries = [q for lst in subjects.values() for q in lst]
    # print(all_queries)

    repos = search_repos(g, all_queries, limit=12)

    repo_urls = [repo.html_url for repo in repos]

    base_dir = "repos"
    os.makedirs(base_dir, exist_ok=True)

    for url in tqdm(repo_urls):
        name = url.split("/")[-1]
        path = os.path.join(base_dir, name)
        if not os.path.exists(path):
            try:
                print(f"Cloning {name}...")
                Repo.clone_from(url, path)
                success += 1
            except Exception as e:
                print(f"Skipping {name} due to error {e}")
                if os.path.exists(path):
                    shutil.rmtree(path, onexc=remove_readonly)

        if success >= target:
            break

    rl_json = g.get_rate_limit().raw_data

    print("Search:", rl_json["resources"].get("search"))


if __name__ == '__main__':
    main()