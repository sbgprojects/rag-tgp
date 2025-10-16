import os
import glob
import time
import sys
from tqdm import tqdm
import pandas as pd
from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    UnstructuredCSVLoader,
    Docx2txtLoader,
    UnstructuredMarkdownLoader,
    JSONLoader,
)
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

# ---------- CONFIG ----------
load_dotenv()
DOCS_DIR = "./documents"
CHROMA_DIR = "./chroma_db"
# Chunking configuration
CHUNK_SIZE = 800  # Smaller chunks for more focused context
CHUNK_OVERLAP = 150  # Increased overlap for better context continuity
LOADING_BATCH_SIZE = 5  # Number of files to process in each loading batch
INDEXING_BATCH_SIZE = 30  # Smaller batch size for better memory management

# Text cleaning patterns
import re
CLEANING_PATTERNS = [
    (r'\s+', ' '),  # Replace multiple spaces with single space
    (r'\n{3,}', '\n\n'),  # Replace 3+ newlines with double newline
    (r'[\u200b-\u200f\u2028-\u202f\u205f\u2060\u3000]', ' '),  # Replace special spaces with normal space
    (r'\xa0', ' '),  # Replace non-breaking spaces
    (r'\u2022', '•'),  # Preserve bullet points
    (r'\u2013|\u2014', '-'),  # Normalize different dash types
]
# ----------------------------


def clean_text(text: str) -> str:
    """Clean and normalize text content."""
    if not isinstance(text, str):
        text = str(text)
    for pattern, replacement in CLEANING_PATTERNS:
        text = re.sub(pattern, replacement, text)
    return text.strip()

def _extract_financial_metadata(df: pd.DataFrame) -> dict:
    """Extract financial metadata from DataFrame columns."""
    metadata = {
        "financial_indicators": [],
        "time_periods": [],
        "contains_currency": False,
        "contains_percentages": False,
        "row_count": len(df)
    }
    
    # Common financial indicators and their variations
    financial_terms = [
        'revenue', 'income', 'expense', 'profit', 'loss', 'ebitda', 'cash flow',
        'balance sheet', 'p&l', 'income statement', 'assets', 'liabilities',
        'equity', 'roi', 'roa', 'roe', 'margin', 'debt', 'inventory', 'cogs',
        'gross profit', 'operating profit', 'net profit', 'ebit', 'eps',
        'dividend', 'depreciation', 'amortization', 'turnover'
    ]
    
    # Check columns for financial indicators and data types
    for col in df.columns:
        col_str = str(col).lower()
        
        # Detect financial indicators in column names
        for term in financial_terms:
            if term in col_str and term not in metadata["financial_indicators"]:
                metadata["financial_indicators"].append(term)
        
        # Detect time periods (years, quarters, months)
        if any(x in col_str for x in ['year', 'quarter', 'month', 'date', 'period']):
            metadata["time_periods"].append(str(col))
        
        # Check for currency values
        if df[col].dtype in ['float64', 'int64'] and df[col].abs().max() > 1000:
            metadata["contains_currency"] = True
        
        # Check for percentage values
        if any('%' in str(x).lower() for x in df[col].dropna().head(10)):
            metadata["contains_percentages"] = True
    
    return metadata

def excel_loader(file_path: str) -> list[Document]:
    """A specialized loader for financial Excel files with enhanced metadata."""
    try:
        # Read all sheets if multiple exist
        xls = pd.ExcelFile(file_path, engine='openpyxl')
        documents = []
        
        for sheet_name in xls.sheet_names:
            try:
                df = pd.read_excel(xls, sheet_name=sheet_name, engine='openpyxl')
                
                # Clean column names and drop empty rows/columns
                df = df.dropna(how='all').dropna(axis=1, how='all')
                df.columns = [str(col).strip() for col in df.columns]
                
                # Skip empty dataframes
                if df.empty:
                    continue
                
                # Extract financial metadata
                metadata = _extract_financial_metadata(df)
                metadata.update({
                    "source": os.path.basename(file_path),
                    "sheet_name": sheet_name,
                    "content_type": "financial_data",
                    "file_type": "excel",
                    "columns": list(df.columns)
                })
                
                # Format the table with financial context
                table_str = df.to_markdown(index=False, tablefmt="github")
                
                # Add financial context header
                financial_context = []
                if metadata["financial_indicators"]:
                    financial_context.append("Financial indicators: " + 
                                         ", ".join(metadata["financial_indicators"]))
                if metadata["time_periods"]:
                    financial_context.append("Time periods: " + 
                                          ", ".join(metadata["time_periods"]))
                
                header = f"Financial Data: {os.path.basename(file_path)} - {sheet_name}\n"
                if financial_context:
                    header += "\n".join(financial_context) + "\n\n"
                
                # Create document with enhanced financial context
                doc = Document(
                    page_content=header + table_str,
                    metadata=metadata
                )
                documents.append(doc)
                
            except Exception as e:
                print(f"  [WARNING] Error processing sheet '{sheet_name}': {str(e)[:100]}")
                continue
        
        return documents
    
    except Exception as e:
        print(f"  [ERROR] Failed to load Excel file {os.path.basename(file_path)}: {str(e)[:200]}")
        return []


# Map file extensions to their respective loader classes or functions
LOADER_MAPPING = {
    ".pdf": PyPDFLoader,
    ".txt": lambda p: TextLoader(p, encoding="utf-8"),
    ".csv": UnstructuredCSVLoader,
    ".docx": Docx2txtLoader,
    ".md": UnstructuredMarkdownLoader,
    ".json": lambda p: JSONLoader(p, jq_schema=".", text_content=True),
    ".xlsx": excel_loader,
    ".xls": excel_loader,
}


def preprocess_document(content: str, metadata: dict) -> str:
    """Apply preprocessing to document content."""
    # Clean the text
    content = clean_text(content)
    
    # Add document title/header
    doc_type = os.path.splitext(metadata["source"])[1].upper()
    header = f"[Document: {metadata['source']} | Type: {doc_type}]\n\n"
    return header + content

def load_document_batch(file_paths: list[str]) -> tuple[list[Document], int, dict]:
    """Load a batch of documents with enhanced processing and metadata."""
    documents = []
    skipped = 0
    doc_counts = {ext: 0 for ext in LOADER_MAPPING}
    
    for file_path in file_paths:
        file_ext = os.path.splitext(file_path)[1].lower()
        if file_ext not in LOADER_MAPPING:
            continue
            
        loader_func = LOADER_MAPPING[file_ext]
        
        try:
            # Load the document(s)
            loaded_docs = loader_func(file_path)
            if hasattr(loader_func, 'load'):
                loaded_docs = loaded_docs.load()
            
            if not isinstance(loaded_docs, list):
                loaded_docs = [loaded_docs]
            
            # Process each document
            for doc in loaded_docs:
                if not doc.page_content or not doc.page_content.strip():
                    continue
                    
                # Prepare metadata
                metadata = {
                    "source": os.path.basename(file_path),
                    "file_path": file_path,
                    "file_type": file_ext,
                    "file_size": f"{os.path.getsize(file_path) / 1024:.1f} KB"
                }
                
                # Clean and preprocess content
                content = preprocess_document(doc.page_content, metadata)
                
                # Create document with enhanced metadata
                processed_doc = Document(
                    page_content=content,
                    metadata=metadata
                )
                documents.append(processed_doc)
                doc_counts[file_ext] = doc_counts.get(file_ext, 0) + 1
                
        except Exception as e:
            error_msg = str(e)
            print(f"  [ERROR] Failed to process {os.path.basename(file_path)}: {error_msg[:100]}")
            skipped += 1
            
    return documents, skipped, doc_counts

def load_all_documents(documents_dir=DOCS_DIR, max_retries=3) -> list[Document]:
    """
    Loads all supported documents from a directory in batches, normalizes them, and filters empty ones.
    
    Args:
        documents_dir: Directory containing documents to load
        max_retries: Maximum number of retries for failed files
        
    Returns:
        List of processed Document objects
    """
    start_time = time.time()
    print(f"\n[INFO] Starting document load from directory: '{documents_dir}'")

    # First, gather all files with supported extensions
    all_files = []
    file_counts = {ext: 0 for ext in LOADER_MAPPING}
    failed_files = []

    # Count files by extension first
    for root, _, files in os.walk(documents_dir):
        for file in files:
            file_path = os.path.join(root, file)
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in LOADER_MAPPING:
                all_files.append(file_path)
                file_counts[file_ext] += 1

    total_files = len(all_files)
    if total_files == 0:
        print("[WARNING] No supported files found in the documents directory!")
        return []
        
    print(f"[INFO] Found {total_files} supported files to process.")
    print("  File counts by type:")
    for ext, count in file_counts.items():
        if count > 0:
            print(f"  - {ext.upper()}: {count} files")

    # Process files in batches
    all_documents = []
    total_skipped = 0
    total_processed = 0
    doc_counts = {ext: 0 for ext in LOADER_MAPPING}
    
    # Process in batches with retries
    for i in tqdm(range(0, total_files, LOADING_BATCH_SIZE), 
                 desc="📂 Loading files", 
                 unit="batch"):
        batch_files = all_files[i:i + LOADING_BATCH_SIZE]
        batch_docs = []
        batch_skipped = 0
        batch_counts = {ext: 0 for ext in LOADER_MAPPING}
        
        # Process each file in the batch with retries
        for file_path in batch_files:
            file_ext = os.path.splitext(file_path)[1].lower()
            
            # Skip if no loader for this file type
            if file_ext not in LOADER_MAPPING:
                continue
                
            # Try to load the document with retries
            for attempt in range(max_retries + 1):
                try:
                    # Load the document
                    if file_ext in ['.xlsx', '.xls']:
                        docs = excel_loader(file_path)
                    else:
                        loader = LOADER_MAPPING[file_ext](file_path)
                        if hasattr(loader, 'load'):
                            docs = loader.load()
                        else:
                            docs = [Document(page_content=loader)]
                    
                    # Process and add valid documents
                    if docs and isinstance(docs, list):
                        valid_docs = [
                            Document(
                                page_content=clean_text(doc.page_content),
                                metadata={
                                    'source': os.path.basename(file_path),
                                    'file_path': file_path,
                                    'file_type': file_ext,
                                    **doc.metadata
                                }
                            ) for doc in docs if doc.page_content and doc.page_content.strip()
                        ]
                        
                        if valid_docs:
                            batch_docs.extend(valid_docs)
                            batch_counts[file_ext] += len(valid_docs)
                        else:
                            batch_skipped += 1
                            print(f"  [WARN] No valid content in {os.path.basename(file_path)}")
                    else:
                        batch_skipped += 1
                        print(f"  [WARN] Failed to load {os.path.basename(file_path)}")
                    
                    break  # Success, exit retry loop
                    
                except Exception as e:
                    if attempt == max_retries:
                        batch_skipped += 1
                        failed_files.append((file_path, str(e)))
                        print(f"  [ERROR] Failed to process {os.path.basename(file_path)} after {max_retries} attempts: {str(e)[:150]}")
                    else:
                        time.sleep(1)  # Wait before retry
                        continue
        
        all_documents.extend(batch_docs)
        total_skipped += batch_skipped
        total_processed += len(batch_files)
        
        # Update document counts
        for ext, count in batch_counts.items():
            doc_counts[ext] += count
    
    # Print summary
    duration = time.time() - start_time
    print(f"\n[SUCCESS] Processing complete in {duration:.1f} seconds")
    print(f"  - Files processed: {total_processed}")
    print(f"  - Documents created: {len(all_documents)}")
    print("  Documents by type:")
    for ext, count in doc_counts.items():
        if count > 0:
            print(f"    - {ext.upper()}: {count} documents")
    
    if total_skipped > 0:
        print(f"  - Skipped {total_skipped} empty or failed documents")
    
    if failed_files:
        print("\n[WARNING] Failed to process the following files:")
        for file_path, error in failed_files[:10]:  # Show first 10 failures
            print(f"  - {os.path.basename(file_path)}: {error[:100]}...")
        if len(failed_files) > 10:
            print(f"  ... and {len(failed_files) - 10} more")
    
    if not all_documents:
        print("\n[ERROR] No documents were successfully loaded!")
        
    return all_documents


def split_documents(documents: list[Document], batch_size: int = 20) -> list[Document]:
    """Splits documents into smaller chunks with enhanced processing."""
    start_time = time.time()
    total_docs = len(documents)
    if not total_docs:
        return []

    print(f"\n[INFO] Splitting {total_docs} documents into chunks...")

    # Enhanced text splitter with better separators
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=[
            "\n\n",  # Double newlines
            "\n",     # Single newlines
            ". ",      # Period followed by space
            " ",        # Space
            ""          # Any character
        ],
        keep_separator=True
    )

    all_chunks = []
    processed = 0

    # Process documents in smaller batches
    with tqdm(total=total_docs, desc="✂️  Splitting", unit="doc") as pbar:
        for i in range(0, total_docs, batch_size):
            batch = documents[i:i + batch_size]
            try:
                # Process batch
                chunks = splitter.split_documents(batch)
                all_chunks.extend(chunks)
                processed += len(batch)
                pbar.update(len(batch))
                pbar.set_postfix(chunks=len(all_chunks))
            except Exception as e:
                # If batch fails, process documents one by one
                print(
                    f"\n[WARN] Batch split failed, processing individually: {str(e)[:100]}")
                for doc in batch:
                    try:
                        chunks = splitter.split_documents([doc])
                        all_chunks.extend(chunks)
                        processed += 1
                        pbar.update(1)
                        pbar.set_postfix(chunks=len(all_chunks))
                    except Exception as e:
                        print(
                            f"  [WARN] Failed to split document: {str(e)[:100]}")
                        pbar.update(1)

    duration = time.time() - start_time
    print(f"[SUCCESS] Split {total_docs} documents into {len(all_chunks)} chunks "
          f"in {duration:.1f} seconds (avg: {duration/max(1, total_docs):.2f}s/doc)")

    return all_chunks


def _has_valid_chroma_dir(persist_dir: str) -> bool:
    """Check if the Chroma persist directory looks valid."""
    if not os.path.isdir(persist_dir):
        return False
    sqlite_path = os.path.join(persist_dir, "chroma.sqlite3")
    return os.path.isfile(sqlite_path) and os.path.getsize(sqlite_path) > 0


def process_indexing_batch(chunks_batch: list[Document], vector_store: Chroma = None):
    """Process a single batch of chunks for indexing."""
    if not chunks_batch:
        return vector_store
        
    if vector_store is None:
        # First batch - create a new vector store
        return Chroma.from_documents(
            documents=chunks_batch,
            embedding=OpenAIEmbeddings(),
            persist_directory=CHROMA_DIR
        )
    else:
        # Add to existing vector store
        vector_store.add_documents(chunks_batch)
        return vector_store

def clean_document_metadata(doc: Document) -> Document:
    """Clean document metadata by removing any complex types."""
    if not hasattr(doc, 'metadata') or not doc.metadata:
        return doc
    
    cleaned_metadata = {}
    for key, value in doc.metadata.items():
        # Only keep simple types that Chroma can handle
        if isinstance(value, (str, int, float, bool)) or value is None:
            cleaned_metadata[key] = value
        # Convert lists to strings
        elif isinstance(value, (list, tuple, set)):
            cleaned_metadata[key] = str(value)
        # Convert dictionaries to strings
        elif isinstance(value, dict):
            cleaned_metadata[key] = str(value)
    
    doc.metadata = cleaned_metadata
    return doc

def build_or_load_index(chunks: list[Document], persist_dir=CHROMA_DIR, force_rebuild: bool = False):
    """Builds a new Chroma index in batches or loads an existing one."""
    if not chunks:
        print("[WARNING] No documents to index!")
        return None
        
    print(f"\n[INFO] Building vector store with {len(chunks)} chunks...")
    
    # Initialize embeddings with optimized settings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        chunk_size=50,  # Process 50 documents at a time
        max_retries=5,   # More retries for reliability
        request_timeout=30,  # 30 second timeout
        show_progress_bar=True
    )
    
    # Process in smaller batches
    batch_size = 50  # Reduced batch size for better stability
    vectordb = None
    
    try:
        # Ensure the directory exists
        os.makedirs(persist_dir, exist_ok=True)
        
        # First, try to load existing index if not forcing rebuild
        if not force_rebuild and os.path.exists(os.path.join(persist_dir, 'chroma.sqlite3')):
            try:
                print("[INFO] Loading existing Chroma index...")
                vectordb = Chroma(
                    persist_directory=persist_dir,
                    embedding_function=embeddings
                )
                print("[INFO] Successfully loaded existing Chroma index")
                return vectordb
            except Exception as e:
                print(f"[WARN] Failed to load existing index, creating new one: {str(e)}")
        
        # If we get here, we need to create a new index
        print("[INFO] Creating new Chroma index...")
        
        # Process documents in batches
        for i in tqdm(range(0, len(chunks), batch_size), desc="📦 Indexing batches"):
            batch = chunks[i:i + batch_size]
            
            if vectordb is None:
                # First batch - create a new vector store
                # Clean metadata before creating the vector store
                cleaned_batch = [clean_document_metadata(doc) for doc in batch]
                vectordb = Chroma.from_documents(
                    documents=cleaned_batch,
                    embedding=embeddings,
                    persist_directory=persist_dir
                )
            else:
                # Clean and add to existing vector store
                cleaned_batch = [clean_document_metadata(doc) for doc in batch]
                vectordb.add_documents(cleaned_batch)
            
            # Persist after each batch
            if hasattr(vectordb, 'persist'):
                vectordb.persist()
            print(f"\r[INFO] Processed {min(i + len(batch), len(chunks))}/{len(chunks)} chunks", end="")
        
        # Final persist to be safe
        if vectordb is not None and hasattr(vectordb, 'persist'):
            vectordb.persist()
            
        print("\n[SUCCESS] Vector store created successfully")
        return vectordb
        
    except Exception as e:
        print(f"\n[ERROR] Failed to create vector store: {str(e)}")
        if vectordb is not None:
            try:
                if hasattr(vectordb, 'persist'):
                    vectordb.persist()
                    print("[INFO] Partially saved vector store")
            except Exception as save_error:
                print(f"[WARN] Failed to save partial vector store: {str(save_error)}")
        return None


def index_all_documents(force_rebuild: bool = False):
    """The main function to orchestrate the document indexing process."""
    print("\n--- Starting Document Indexing Pipeline ---\n")
    
    try:
        # Check if we need to rebuild the index
        if not force_rebuild and _has_valid_chroma_dir(CHROMA_DIR):
            print("Found existing Chroma index. Loading...")
            try:
                vectordb = Chroma(
                    persist_directory=CHROMA_DIR,
                    embedding_function=OpenAIEmbeddings(
                        model="text-embedding-3-large",
                        chunk_size=50,
                        max_retries=5,
                        request_timeout=30
                    )
                )
                # Verify the collection has documents
                if hasattr(vectordb, '_collection') and vectordb._collection is not None:
                    doc_count = vectordb._collection.count()
                    if doc_count > 0:
                        print(f"Successfully loaded Chroma index with {doc_count} documents")
                        return vectordb
                print("Existing index is empty or invalid. Rebuilding...")
            except Exception as e:
                print(f"Error loading existing index: {str(e)}. Rebuilding...")
        
        # Ensure documents directory exists
        if not os.path.exists(DOCS_DIR) or not os.path.isdir(DOCS_DIR):
            raise FileNotFoundError(f"Documents directory not found: {DOCS_DIR}")
            
        print("Loading and processing documents...")
        documents = load_all_documents()
        
        if not documents:
            raise ValueError("No valid documents found to index. Please check your documents directory.")
            
        print(f"Successfully loaded {len(documents)} documents")
        print("Splitting documents into chunks...")
        chunks = split_documents(documents)
        
        if not chunks:
            raise ValueError("No valid text chunks were generated from the documents.")
            
        print(f"Building vector store with {len(chunks)} chunks...")
        vectordb = build_or_load_index(chunks, force_rebuild=True)  # Always rebuild if we get here
        
        if vectordb is None:
            raise RuntimeError("Failed to build vector store. Check for errors above.")
            
        print("\n✅ Document Indexing Complete!")
        print(f"   - Documents processed: {len(documents)}")
        print(f"   - Total chunks: {len(chunks)}")
        print(f"   - Vector store location: {os.path.abspath(CHROMA_DIR)}\n")
        return vectordb
        
    except Exception as e:
        print(f"\n❌ Error during document indexing: {str(e)}")
        print("\nTroubleshooting steps:")
        print("1. Verify your documents are in the 'documents' directory")
        print("2. Check that your documents are in a supported format")
        print("3. Ensure your OpenAI API key is valid and has sufficient quota")
        print("4. Check the full error log in app.log")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    # To force a full rebuild, set the FORCE_REBUILD environment variable to "1"
    force = os.getenv("FORCE_REBUILD", "0") == "1"
    
    print("Starting document indexing...")
    vectordb = index_all_documents(force_rebuild=force)
    
    if vectordb is not None:
        print("\n✅ Document indexing completed successfully!")
        if hasattr(vectordb, '_collection') and vectordb._collection is not None:
            print(f"   - Documents indexed: {vectordb._collection.count()}")
        print(f"   - Vector store location: {os.path.abspath(CHROMA_DIR)}")
    else:
        print("\n❌ Document indexing failed. Please check the error messages above.")
        sys.exit(1)
