import os
import PyPDF2

def save_uploaded_file(uploaded_file, upload_dir="assets/sample_files"):
    """
    Save the uploaded file to the assets folder.
    """
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    file_path = os.path.join(upload_dir, uploaded_file.name)
    
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    return file_path


def extract_text_from_pdf(file_path, pages=None):
    """
    Extract text from a PDF file.
    pages: list of page numbers (0-indexed) to extract, None for all pages.
    """
    text = ""
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        total_pages = len(reader.pages)
        
        if pages is None:
            pages = range(total_pages)
        
        for page_num in pages:
            if page_num < total_pages:
                page_text = reader.pages[page_num].extract_text()
                if page_text:
                    text += page_text + "\n"
    
    return text


def extract_text_from_txt(file_path):
    """
    Extract text from a TXT file.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def get_pdf_total_pages(file_path):
    """
    Get the total number of pages in a PDF.
    """
    try:
        with open(file_path, "rb") as f:
            reader = PyPDF2.PdfReader(f)
            return len(reader.pages)
    except Exception as e:
        print(f"Error reading PDF: {e}")
        return 0
