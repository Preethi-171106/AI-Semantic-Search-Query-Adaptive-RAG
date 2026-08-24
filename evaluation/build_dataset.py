import json
import os
import sys
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ensure UTF-8 output on Windows consoles
if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

VALID_CATEGORIES = [
    "Exact Keyword",
    "Semantic",
    "Mixed",
    "Multi-term",
    "Challenging"
]

VALID_DIFFICULTIES = ["Easy", "Medium", "Hard"]


def extract_and_chunk_pdf(
    pdf_path: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100,
    max_pages: int = None
) -> list[str]:
    """
    Extract text and chunk PDF using the identical pipeline as the main application.
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF document not found at: {pdf_path}")

    reader = PdfReader(pdf_path)
    pages = reader.pages if max_pages is None else reader.pages[:max_pages]

    text = ""
    for page in pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_text(text)
    return chunks


def load_dataset(dataset_path: str = "evaluation/dataset.json") -> list[dict]:
    """
    Load ground-truth evaluation dataset from JSON file.
    """
    if not os.path.exists(dataset_path):
        return []
    with open(dataset_path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_dataset(dataset: list[dict], dataset_path: str = "evaluation/dataset.json"):
    """
    Save verified evaluation dataset to JSON file.
    """
    os.makedirs(os.path.dirname(dataset_path), exist_ok=True)
    with open(dataset_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)


def display_chunks_preview(chunks: list[str], max_display: int = 50, search_kw: str = None):
    """
    Helper to inspect chunks and verify chunk IDs for ground truth annotation.
    """
    print(f"\n--- TOTAL CHUNKS AVAILABLE: {len(chunks)} ---")
    count = 0
    for idx, chunk in enumerate(chunks):
        if search_kw and search_kw.lower() not in chunk.lower():
            continue
        snippet = chunk.replace("\n", " ")[:140]
        # Safe print for unicode ligatures
        safe_snippet = snippet.encode("utf-8", "replace").decode("utf-8", "replace")
        print(f"[{idx}] (Len: {len(chunk)} chars): {safe_snippet}...")
        count += 1
        if count >= max_display:
            break
    print(f"--- Displayed {count} chunks matching criteria ---\n")


def add_query_to_dataset(
    dataset_path: str,
    query_id: str,
    query: str,
    document: str,
    category: str,
    difficulty: str,
    relevant_chunks: list[int]
) -> list[dict]:
    """
    Programmatically append a verified ground-truth query to the dataset.
    """
    if category not in VALID_CATEGORIES:
        raise ValueError(f"Category '{category}' is invalid. Must be one of {VALID_CATEGORIES}")
    if difficulty not in VALID_DIFFICULTIES:
        raise ValueError(f"Difficulty '{difficulty}' is invalid. Must be one of {VALID_DIFFICULTIES}")

    dataset = load_dataset(dataset_path)

    # Check for duplicate query
    for item in dataset:
        if item["query"].strip().lower() == query.strip().lower():
            item["relevant_chunks"] = sorted(list(set(relevant_chunks)))
            item["category"] = category
            item["difficulty"] = difficulty
            item["document"] = document
            if "query_id" not in item or not item["query_id"]:
                item["query_id"] = query_id
            save_dataset(dataset, dataset_path)
            return dataset

    entry = {
        "query_id": query_id,
        "query": query,
        "document": document,
        "category": category,
        "difficulty": difficulty,
        "relevant_chunks": sorted(list(set(relevant_chunks)))
    }
    dataset.append(entry)
    save_dataset(dataset, dataset_path)
    return dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build and annotate ground-truth evaluation dataset")
    parser.add_argument("--pdf", type=str, default="Data/Tutorial_EDIT_compressed.pdf", help="Path to PDF document")
    parser.add_argument("--search", type=str, default=None, help="Search keyword to find relevant chunk IDs")
    parser.add_argument("--max-display", type=int, default=30, help="Maximum number of chunks to display")
    parser.add_argument("--view-chunk", type=int, default=None, help="View full content of a specific chunk ID")
    args = parser.parse_args()

    chunks = extract_and_chunk_pdf(args.pdf)
    print(f"Loaded {len(chunks)} chunks from {args.pdf}")

    if args.view_chunk is not None:
        if 0 <= args.view_chunk < len(chunks):
            print(f"\n--- CHUNK [{args.view_chunk}] CONTENT ---")
            print(chunks[args.view_chunk])
            print("---------------------------------\n")
        else:
            print(f"Error: Chunk index {args.view_chunk} out of range [0, {len(chunks)-1}]")
    elif args.search:
        display_chunks_preview(chunks, max_display=args.max_display, search_kw=args.search)
    else:
        display_chunks_preview(chunks, max_display=args.max_display)
