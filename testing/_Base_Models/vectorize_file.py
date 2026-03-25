from transformers import pipeline
from pathlib import Path
from PyPDF2 import PdfReader


class Vectorized_File():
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
        subject_embedding = self.BM_subject(extracted_text, self.subject_labels)["scores"]
        print("Embedded Subject")

        # Base Model: Assignment
        assignment_embedding = self.BM_assignment(image=str(image_path), candidate_labels=self.assignment_labels)
        scores = [dictionary["score"] for dictionary in assignment_embedding]
        print("Embedded Assignment")

        # combine labels
        self.embedded_file = subject_embedding + scores

        # -------------------------------------------
 

        # ensure vector size matches summation of label sizes
        assert len(self.embedded_file) == sum([len(self.subject_labels), len(self.assignment_labels)])

        return self.embedded_file, self.original_file_name