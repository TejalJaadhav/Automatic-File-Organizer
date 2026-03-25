
README — Automatic File Organizer

Project Overview
----------------

The Automatic File Organizer is a multimodal Machine Learning system that:

- Reads and converts files (PDF, JPG, PNG, TXT, md).
- Extracts text and image content.
- Classifies files using text and image models.
- Generates combined embeddings.
- Performs hierarchical clustering.
- Builds an organized folder structure based on similarity.

Models Used
-----------

Text Model (Zero-Shot Classification):
    facebook/bart-large-mnli

Image Model (Zero-Shot Image Classification):
    google/siglip2-base-patch16-224

These models produce assignment type and subject type scores,
which are merged into one embedding vector.

Supported Input File Types
--------------------------

Supported file types:
    .pdf, .jpg, .jpeg, .png, .txt

Each file is converted into:
    - PDF for text model (BART)
    - JPG for image model (SigLIP2)

Pipeline Summary
----------------

Step 0 — Data Extraction (dataset_extraction/)

Step 1 — File Conversion (convert_file.py)

- Converts PDF to JPG
- Converts text files to JPG and PDF
- Converts PNG/JPEG to JPG
  Functions:
  X_to_PIL()   converts file to JPG
  X_to_PDF()   converts file to PDF

Step 2 — Base Models (vectorize_file.py)

- Extract text from PDF → BART prediction
- Load JPG → SigLIP2 prediction
- Combine embedding:
  [subject scores] + [assignment scores]
  Pipeline:
  BaseModels_Pipeline()

Step 3 — Clustering (MetaModel.py)

- Uses cosine similarity
- Performs Agglomerative Clustering
- Generates dendrogram and merge history
  Function:
  MetaModel()

Optional — Folder Reconstruction:
    linkage_to_nested_folders()

Running Pipelines
-----------------

To generate embeddings:
    embeddings, file_names, original_file_names =
        BaseModels_Pipeline("input_folder/", subject_labels, assignment_labels, supported_file_types)

To cluster:
    MetaModel(embeddings, file_names, original_file_names)

Workflow Diagram
----------------

[Input Files]
    ↓
File Conversion (to PDF/JPG)
    ↓
Base Models (BART + SigLIP2)
    ↓
Combined Embedding
    ↓
Hierarchical Clustering
    ↓
Dendrogram + Folder Structure

Members
-------

Ronald Yu
Joseph Tesoriero
Tejal Jadhav

Notes
-----

- Every file must have .pdf and .jpg versions before embedding.
- BART handles text predictions.
- SigLIP handles image predictions.
- Combined embeddings improve clustering accuracy.

Future Work
-----------

- Improve assignment/subject tagging accuracy
- Support additional file formats (audio/video)
- Use a static/predefined folder structure for better tagging, allowing folder paths to be used for similarity as well when filing to find the best folder
- Method of converting a dendrogram to a valid and readable folder structure is needed (our main hurdle)
- Label tuning for additional or better suited features could help
- Maybe a variant of heirarchial clustering could be implented to cluster multiple neighbors withiin a certain similarity would help with cascading folders
