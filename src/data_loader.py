"""
Excel Knowledge Base Loader.

Purpose: Read an Excel file and convert each row into a natural-language "chunk" (sentence)
so the embedding model can understand it better than raw table cells.
"""

import os
import pandas as pd

try:
    from src.config import RAW_EXCEL_DIR
except ImportError:
    from config import RAW_EXCEL_DIR


def find_excel_file(folder: str = RAW_EXCEL_DIR) -> str:
    """Find the first .xlsx or .xls file in the folder."""
    for fname in os.listdir(folder):
        if fname.lower().endswith((".xlsx", ".xls")):
            return os.path.join(folder, fname)
    raise FileNotFoundError(f"No Excel file found in {folder}")


def row_to_text(row: pd.Series) -> str:
    """
    Convert an Excel row into a natural sentence.
    Example:
    'Product Smart LED Bulb 9W (ID: P001) belongs to category Smart Home.
     Price is 1200 PKR. Stock status: In Stock. Warranty: 1 Year.
     Description: WiFi-enabled color changing LED bulb...'
    """
    parts = []
    for col_name, value in row.items():
        if pd.isna(value):
            continue
        parts.append(f"{col_name}: {value}")
    return ". ".join(parts)


def load_excel_as_chunks(file_path: str = None) -> list[dict]:
    """
    Load the Excel file and return a list of chunks.
    Each chunk is a dict: {"id": row_index, "text": "...", "raw_row": {...}}
    """
    if file_path is None:
        file_path = find_excel_file()

    df = pd.read_excel(file_path)
    df = df.dropna(how="all")  # Remove completely empty rows

    chunks = []
    for idx, row in df.iterrows():
        text = row_to_text(row)
        chunks.append({
            "id": int(idx),
            "text": text,
            "raw_row": row.to_dict()
        })
    return chunks


if __name__ == "__main__":
    # Quick test — run directly to see how chunks are formed
    chunks = load_excel_as_chunks()
    print(f"Total chunks loaded: {len(chunks)}\n")
    print("Sample chunk (row 0):")
    print(chunks[0]["text"])
    print("\nSample chunk (row 5):")
    print(chunks[5]["text"])