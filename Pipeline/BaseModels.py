from transformers import pipeline
from pathlib import Path
from PyPDF2 import PdfReader
import shutil
from Pipeline.FileConversion import X_to_PDF, X_to_PIL
import torch
import numpy as np

from transformers import pipeline
from pathlib import Path
from PyPDF2 import PdfReader


class BaseModels():
    """
    Class for vectorizing files. Takes the folder path and file name as input.\n
    The class searches the folder for a PDF and JPG/JPEG version of the file name.\n
    The file will then be vectorized using the base models.\n
    The class data type is a list.\n
    BM = Base Model
    """
    
    # === constructor ===
    def __init__(self, folder_path: str, file_name: str, file_type: str, BM_subject: pipeline, BM_assignment: pipeline, subject_labels: list, assignment_labels: list):
        self.folder_path = folder_path
        self.file_name = file_name
        self.original_file_name = file_name + "." + file_type
        self.BM_subject = BM_subject
        self.BM_assignment = BM_assignment
        self.subject_labels = subject_labels
        self.assignment_labels = assignment_labels
        self.embedded_file = [] # initialize vector to return later

    # === embedding function ===
    def embed(self):        
        # get the file paths for each valid type
        pdf_path = Path(self.folder_path + self.file_name + ".pdf")
        jpg_path = Path(self.folder_path + self.file_name + ".jpg")
        jpeg_path = Path(self.folder_path + self.file_name + ".jpeg")
        image_path = jpg_path

        # ensure that there is a PDF and JPG/JPEG for the input file
        if not pdf_path.exists(): raise Exception(f"Error occurred during Base Model Embedding: {self.folder_path + self.file_name}.pdf does not exist.")
        if not jpg_path.exists():
            image_path = jpeg_path
            if not jpeg_path.exists(): 
                image_path = None
                raise Exception(f"Error occurred during Base Model Embedding: {self.folder_path + self.file_name}.jpg/jpeg does not exist. Must have jpg or jpeg version.")

        # -------------------------------------------

        # Base Model: Subject
        reader = PdfReader(pdf_path)
        extracted_text = reader.pages[0].extract_text()

        subject_labeling = self.BM_subject(extracted_text, self.subject_labels, top_k=None)

        label_score = dict(zip(subject_labeling["labels"], subject_labeling["scores"]))
        print(sorted(label_score.items()))
        label_score = dict(sorted(label_score.items()))
        print("embedding", label_score)

        subjecting_embedding = []
        for value in label_score.values(): subjecting_embedding.append(value)


        # label_score_embedded = [label_score[label] for label in subject_labeling]
        # print('reordered label scores',label_score_embedded)

        print("Subject Embeddings and Scores:\n")
        print(subject_labeling)
        print('\n')

        # subject_embedding = subject_labeling["scores"]
        # print("subject embedding:", subject_embedding)
        print("subject embedding:", subjecting_embedding)
        print("Embedded Subject")
        print('\n')

        # Base Model: Assignment
        assignment_embedding = self.BM_assignment(image=str(image_path), candidate_labels=self.assignment_labels, top_k=None)
        
        print("Assignment Embeddings and Scores:\n")
        for row in assignment_embedding: print(row)
        
        scores = [dictionary["score"] for dictionary in assignment_embedding]
        print("Embedded Assignment")        

        # Scale Subjects (want subject to be the dominating term)
        print("Scaling subject values in vector")
        scaled_subject_embedding = list(np.array(subjecting_embedding) * 2)


        # Scale Subjects (want subject to be the dominating term)
        print("Scaling assignment values in vector")
        scaled_scores = list(np.array(scores) * 1)

        # combine labels
        embedded_file = scaled_subject_embedding + scaled_scores

        # normalize
        self.embedded_file = embedded_file / np.linalg.norm(embedded_file)

        # -------------------------------------------
 

        # ensure vector size matches summation of label sizes
        assert len(self.embedded_file) == sum([len(self.subject_labels), len(self.assignment_labels)])

        return self.embedded_file, self.original_file_name


def BaseModels_Pipeline(input_folder: str, subject_labels: list, assignment_labels: list, supported_file_types):

    # === config ===
    SUPPORTED_FILETYPES = supported_file_types
    
    # === get file paths and names of each file ===
    input_folder = Path(input_folder)
    files_read = []
    files_not_read = []
    file_names = []
    file_extensions = []
    embeddings = []
    original_file_names = []

    # exceptions
    if not input_folder.is_dir(): raise Exception("Input folder DNE.")
    if not any(input_folder.iterdir()): raise Exception("Input folder empty.")
    
    # read files
    for file_path in input_folder.iterdir():
        if file_path.is_file():
            if file_path.suffix.lower() in SUPPORTED_FILETYPES:
                files_read.append(str(file_path))
                file_names.append(str(file_path.name)[:-len(file_path.suffix.lower())])
                file_extensions.append(file_path.suffix.lower()[1:])
            else:
                files_not_read.append(str(file_path))

    
    # === copy files to temp folder, create jpg/jpeg and pdf versions of each file ===
    # pdf text extractor needs pdf, image labeler needs jpg/jpeg
    temp_path = Path("temp/")
    if Path("temp/").exists(): shutil.rmtree(path=temp_path)
    temp_path.mkdir(exist_ok=False)
    
    # copy files to temp
    for file_path in files_read: 
        shutil.copy(src=str(file_path), dst=str(temp_path))

    # create pdf and jpg/jpeg versions
    for file_path in temp_path.iterdir():
        X_to_PDF(file_path=str(file_path))
        X_to_PIL(file_path=str(file_path), only_first_page=True)


    # === instatiate models ===
    BM_subject = pipeline(
        "zero-shot-classification",
        model="facebook/bart-large-mnli",
        multi_label=True
    )
    BM_assignment = pipeline(
        task="zero-shot-image-classification", 
        model="google/siglip2-base-patch16-224",
        device=0, 
        dtype=torch.bfloat16
    )

    # === vectorize each file ===
    # testing probably needs to be done to decide how we create the vectors
    indexes_to_remove = []
    for file_name, file_extension in zip(file_names, file_extensions):
        try:
            vectorized_file, original_file_name = BaseModels(
                folder_path="temp/", 
                file_name=file_name, 
                file_type=file_extension,
                BM_subject=BM_subject,
                BM_assignment=BM_assignment,
                subject_labels=subject_labels,
                assignment_labels=assignment_labels
            ).embed()
            embeddings.append(vectorized_file)
            original_file_names.append(original_file_name)
        except:
            indexes_to_remove.append( file_names.index(file_name) )
            
    # === remove bad files ===
    filtered_file_names = [name for idx, name in enumerate(file_names) if idx not in indexes_to_remove]
    # filtered_file_extensions = [extension for idx, extension in file_extensions if idx not in indexes_to_remove]
    # filtered_files_read = [name for idx, name in files_read if idx not in indexes_to_remove]
        
    # === remove temp folder ===
    shutil.rmtree(Path("temp/"))

    return embeddings, filtered_file_names, original_file_names
    
