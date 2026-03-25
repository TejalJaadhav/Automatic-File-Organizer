from pdf2image import convert_from_path
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import os
import textwrap
from fpdf import FPDF


def X_to_PIL(file_path: str, only_first_page: bool = False):
    """
    Function to convert a file to a PIL file (JPG or JPEG).
    - Saves the converted file to the same location as the original.
    - Returns the path of the converted file. 
    """
    # === get file extension ===
    file_extension = Path(file_path).suffix.lower()

    # === JPG/JPEG -> JPG/JPEG (no conversion needed) ===      
    if file_extension in [".jpg", ".jpeg"]: 
        return file_path

    # === PDF -> JPG ===
    elif file_extension in [".pdf"]: 
        # Convert all PDF pages to PIL images
        pages = convert_from_path(file_path, dpi=200)

        # Convert all to RGB to avoid mode mismatch
        pages = [page.convert("RGB") for page in pages]

        # Compute max width and height
        widths = [page.size[0] for page in pages]
        heights = [page.size[1] for page in pages]
        final_width = max(widths)
        final_height = max(heights) if only_first_page else sum(heights)

        # Create a blank canvas
        long_img = Image.new("RGB", (final_width, final_height), "white")
        
        # If save only first page
        if only_first_page: long_img.paste(pages[0])
        else:
            y_offset = 0
            for page in pages:
                long_img.paste(page, (0, y_offset))
                y_offset += page.size[1]
            

        # Save image
        new_path = file_path[0: len(file_path) - len(file_extension) ] + ".jpg"
        long_img.save(new_path)
        return new_path
    
    # == TXT -> JPG ===
    elif file_extension in ['.txt']:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read().splitlines()

        img_width=1200
        font_size=20
        font = ImageFont.load_default()
        margin = 20
        max_chars_per_line = 90

        # account for new lines
        wrapped_lines = []
        for line in text:
            if line.strip() == "":
                wrapped_lines.append("")  # preserve blank lines
            else:
                wrapped_lines.extend(textwrap.wrap(line, width=max_chars_per_line))

        # Estimate image height
        line_height = font_size + 6
        img_height = len(wrapped_lines) * line_height + 2 * margin

        img = Image.new("RGB", (img_width, img_height), "white")
        draw = ImageDraw.Draw(img)

        y = margin
        for line in wrapped_lines:
            draw.text((margin, y), line, fill="black", font=font)
            y += line_height

        new_path = file_path[0: len(file_path) - len(file_extension)] + ".jpg"

        # Save image
        img.save(new_path, "JPEG", quality=95)
        return new_path
    
    # == PNG -> JPG ===
    elif file_extension in ['.png']:
        quality = 95
        img = Image.open(file_path).convert("RGB")
        new_path = file_path[0: len(file_path) - len(file_extension)] + ".jpg"
        img.save(new_path, "JPEG", quality=quality)
        return new_path

    # === Unsupported file type ===
    else:
        raise ValueError(
            f"Unsupported input file type '{file_extension}'. "
            "Only PDF and common image formats are supported."
        )    


def X_to_PDF(file_path: str):
    """
    Convert various file formats into PDF.
    - Saves the PDF next to the original file.
    - Returns the path of the new PDF.
    """
    file_extension = Path(file_path).suffix.lower()

    # === PDF -> PDF (no conversion needed) ===
    if file_extension == ".pdf":
        return file_path

    # === Image formats -> PDF ===
    elif file_extension in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif"]:
        img = Image.open(file_path).convert("RGB")

        # Output path
        new_path = file_path[:len(file_path) - len(file_extension)] + ".pdf"

        img.save(new_path, "PDF", resolution=200)
        return new_path
    
    # === TXT -> PDF ===
    elif file_extension in ['.txt']:
        font = "Arial"
        font_size=12
        line_height=8
        
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.set_font(font, size=font_size)

        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                pdf.multi_cell(0, line_height, line.rstrip("\n"))

        new_path = file_path[:len(file_path) - len(file_extension)] + ".pdf"

        pdf.output(new_path)

        return new_path

    # === Unsupported file type ===
    else:
        raise ValueError(
            f"Unsupported input file type '{file_extension}'. "
            "Only PDF and common image formats are supported."
        )