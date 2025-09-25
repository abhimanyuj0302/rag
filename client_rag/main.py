import os
import re
from typing import List, Dict, Any
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

class SOPChunker:
    def __init__(self, optimal_chunk_size=1000, overlap=150):
        self.chunk_size = optimal_chunk_size
        self.overlap = overlap
    
    def chunk_sop(self, sop_text: str, sop_id: str) -> List[Dict[str, Any]]:
        """Chunk a single SOP document"""
        chunks = []
        
        try:
            # Extract YAML frontmatter as separate chunk
            yaml_match = re.match(r'---\n(.*?)\n---', sop_text, re.DOTALL)
            if yaml_match:
                chunks.append({
                    'sop_id': sop_id,
                    'chunk_id': f"{sop_id}_metadata",
                    'chunk_type': 'metadata',
                    'content': yaml_match.group().strip(),
                    'section': 'header'
                })
            
            # Remove YAML frontmatter for content processing
            content = re.sub(r'---\n.*?\n---', '', sop_text, flags=re.DOTALL).strip()
            
            if not content:
                return chunks
            
            # Split by major sections (## headers)
            sections = re.split(r'(?=\n## \d+\. )', content)
            
            for section in sections:
                if not section.strip():
                    continue
                    
                section_title = "Unknown"
                if section.strip().startswith('#'):
                    first_line = section.strip().split('\n')[0]
                    section_title = first_line.replace('#', '').strip()
                
                # Handle procedure section specially
                if 'Step-by-Step Procedure' in section:
                    self._chunk_procedure_section(section, chunks, sop_id)
                else:
                    self._chunk_general_section(section, chunks, sop_id, section_title)
                    
        except Exception as e:
            print(f"Error chunking SOP {sop_id}: {e}")
            
        return chunks
    
    def _chunk_procedure_section(self, section: str, chunks: List, sop_id: str):
        """Chunk procedure section into individual steps"""
        # Extract individual steps
        step_pattern = r'([^[]+?\[Sec \d+\.\d+\])'
        steps = re.findall(step_pattern, section)
        
        for i, step in enumerate(steps):
            if step.strip():
                chunks.append({
                    'sop_id': sop_id,
                    'chunk_id': f"{sop_id}_procedure_step_{i+1}",
                    'chunk_type': 'procedure_step',
                    'content': f"## Step-by-Step Procedure\n{step.strip()}",
                    'section': 'procedure',
                    'step_number': i+1
                })
    
    def _chunk_general_section(self, section: str, chunks: List, sop_id: str, section_title: str):
        """Chunk general sections with overlap if needed"""
        words = section.split()
        
        if len(words) <= self.chunk_size:
            chunks.append({
                'sop_id': sop_id,
                'chunk_id': f"{sop_id}_{section_title.lower().replace(' ', '_')}",
                'chunk_type': 'section',
                'content': section.strip(),
                'section': section_title
            })
        else:
            # Split long sections with overlap
            for i in range(0, len(words), self.chunk_size - self.overlap):
                chunk_text = ' '.join(words[i:i + self.chunk_size])
                chunks.append({
                    'sop_id': sop_id,
                    'chunk_id': f"{sop_id}_{section_title.lower().replace(' ', '_')}_{i//self.chunk_size + 1}",
                    'chunk_type': 'section',
                    'content': chunk_text,
                    'section': section_title
                })

class SOPEmbeddingGenerator:
    def __init__(self, model_name='all-MiniLM-L6-v2'):
        self.model = SentenceTransformer(model_name)
        self.chunks = []
        
    def generate_embeddings(self, chunks: List[Dict]) -> List[Dict]:
        """Generate embeddings for all chunks"""
        if not chunks:
            print("No chunks to generate embeddings for")
            return []
        
        # Extract text content for embedding
        texts = [chunk['content'] for chunk in chunks]
        
        try:
            # Generate embeddings
            embeddings = self.model.encode(texts, convert_to_tensor=False)
            
            # Add embeddings to chunks
            for i, chunk in enumerate(chunks):
                chunk['embedding'] = embeddings[i].tolist()
                
            print(f"Generated embeddings for {len(chunks)} chunks")
            return chunks
                
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            return []

class VectorDBManager:
    def __init__(self, persist_directory: str):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.max_batch_size = 1000  # Very safe batch size
        
    def save_to_vector_db(self, chunks: List[Dict], collection_name: str = "sop_chunks"):
        """Save chunks to ChromaDB vector database in batches"""
        if not chunks:
            print("No chunks to save to vector database")
            return
        
        # Filter out chunks without embeddings
        valid_chunks = [chunk for chunk in chunks if chunk.get('embedding') and len(chunk['embedding']) > 0]
        
        if not valid_chunks:
            print("No valid chunks with embeddings to save")
            return
        
        try:
            # Create or get collection
            collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"description": "SOP Documents Chunks"}
            )
            
            # Split chunks into smaller batches
            total_chunks = len(valid_chunks)
            batches = [valid_chunks[i:i + self.max_batch_size] 
                      for i in range(0, total_chunks, self.max_batch_size)]
            
            print(f"Saving {total_chunks} chunks in {len(batches)} batches (max {self.max_batch_size} per batch)...")
            
            total_saved = 0
            for batch_num, batch_chunks in enumerate(batches, 1):
                try:
                    # Prepare data for ChromaDB
                    documents = []
                    embeddings = []
                    metadatas = []
                    ids = []
                    
                    for i, chunk in enumerate(batch_chunks):
                        documents.append(chunk['content'])
                        embeddings.append(chunk['embedding'])
                        metadatas.append({
                            'sop_id': chunk.get('sop_id', 'unknown'),
                            'chunk_type': chunk.get('chunk_type', 'unknown'),
                            'section': chunk.get('section', 'unknown'),
                            'chunk_id': chunk.get('chunk_id', f"chunk_{total_saved + i}")
                        })
                        ids.append(chunk.get('chunk_id', f"chunk_{total_saved + i}"))
                    
                    # Add batch to collection
                    collection.add(
                        documents=documents,
                        embeddings=embeddings,
                        metadatas=metadatas,
                        ids=ids
                    )
                    
                    batch_size = len(batch_chunks)
                    total_saved += batch_size
                    print(f"✅ Batch {batch_num}/{len(batches)}: Saved {batch_size} chunks (Total: {total_saved}/{total_chunks})")
                    
                except Exception as batch_error:
                    print(f"❌ Error in batch {batch_num}: {batch_error}")
                    # Try saving individual chunks from this batch
                    individual_success = 0
                    for j, chunk in enumerate(batch_chunks):
                        try:
                            collection.add(
                                documents=[chunk['content']],
                                embeddings=[chunk['embedding']],
                                metadatas=[{
                                    'sop_id': chunk.get('sop_id', 'unknown'),
                                    'chunk_type': chunk.get('chunk_type', 'unknown'),
                                    'section': chunk.get('section', 'unknown'),
                                    'chunk_id': chunk.get('chunk_id', f"chunk_{total_saved + j}")
                                }],
                                ids=[chunk.get('chunk_id', f"chunk_{total_saved + j}")]
                            )
                            individual_success += 1
                        except Exception as individual_error:
                            print(f"   Failed to save individual chunk: {individual_error}")
                    
                    total_saved += individual_success
                    print(f"   Saved {individual_success} chunks individually from failed batch")
            
            print(f"🎉 Successfully saved {total_saved} out of {total_chunks} chunks to vector database")
            
        except Exception as e:
            print(f"❌ Critical error saving to vector database: {e}")

def find_sop_files(directory: str) -> List[str]:
    """Find all SOP files in directory and subdirectories"""
    sop_files = []
    
    # Check if directory exists
    if not os.path.exists(directory):
        print(f"Directory does not exist: {directory}")
        return sop_files
    
    extensions = ('.txt', '.md', '.sop', '.yaml', '.yml', '')
    
    try:
        print(f"Searching for SOP files in: {directory}")
        for root, dirs, files in os.walk(directory):
            print(f"Checking directory: {root}")
            print(f"Files found: {files}")
            for file in files:
                file_ext = os.path.splitext(file)[1].lower()
                if file_ext in extensions or file_ext == '':
                    full_path = os.path.join(root, file)
                    sop_files.append(full_path)
                    print(f"Found SOP file: {file}")
                    
    except Exception as e:
        print(f"Error searching for SOP files: {e}")
    
    return sop_files

def read_sop_file(file_path: str) -> str:
    """Read SOP file content"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            print(f"Read {len(content)} characters from {file_path}")
            return content
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return ""

def main():
    # Configuration - FIXED PATH to use sopsfolder
    PROJECT_ROOT = "."  # Current directory where main.py is located
    SOP_DIRECTORY = os.path.join(PROJECT_ROOT, "sops_files")  # Changed to sopsfolder
    VECTOR_DB_PATH = os.path.join(PROJECT_ROOT, "chroma_db")
    
    print("Starting SOP processing pipeline...")
    print(f"Project root: {os.path.abspath(PROJECT_ROOT)}")
    print(f"SOP directory: {os.path.abspath(SOP_DIRECTORY)}")
    
    # List directory contents to debug
    print("\n📁 Directory contents:")
    for item in os.listdir(PROJECT_ROOT):
        item_path = os.path.join(PROJECT_ROOT, item)
        if os.path.isdir(item_path):
            print(f"  📁 {item}/")
            # List contents of sopsfolder if it exists
            if item == "sopsfolder":
                print(f"    Contents of {item}:")
                try:
                    for subitem in os.listdir(item_path):
                        print(f"      📄 {subitem}")
                except Exception as e:
                    print(f"      Error listing contents: {e}")
        else:
            print(f"  📄 {item}")
    
    # Step 1: Find SOP files
    sop_files = find_sop_files(SOP_DIRECTORY)
    print(f"Found {len(sop_files)} SOP files to process...")
    
    if not sop_files:
        print("No SOP files found. Please check:")
        print(f"1. The 'sopsfolder' exists in: {os.path.abspath(PROJECT_ROOT)}")
        print("2. SOP files have extensions like .txt, .md, .sop, etc.")
        print("3. Files are not empty")
        return
    
    # Initialize components
    chunker = SOPChunker()
    embedding_generator = SOPEmbeddingGenerator()
    db_manager = VectorDBManager(VECTOR_DB_PATH)
    
    all_chunks = []
    
    # Step 2: Process each SOP file
    for i, file_path in enumerate(sop_files):
        print(f"\nProcessing SOP {i+1}/{len(sop_files)}: {os.path.basename(file_path)}")
        
        # Read SOP content
        sop_content = read_sop_file(file_path)
        if not sop_content:
            print(f"  ⚠️  Empty file, skipping")
            continue
            
        # Extract SOP ID from filename or content
        sop_id = os.path.splitext(os.path.basename(file_path))[0]
        
        # Extract SOP ID from content if available
        sop_id_match = re.search(r'sop_id:\s*"([^"]+)"', sop_content)
        if sop_id_match:
            sop_id = sop_id_match.group(1)
        
        # Chunk the SOP
        chunks = chunker.chunk_sop(sop_content, sop_id)
        print(f"  ✅ Created {len(chunks)} chunks for {sop_id}")
        
        all_chunks.extend(chunks)
    
    print(f"\nTotal chunks created: {len(all_chunks)}")
    
    if not all_chunks:
        print("No chunks were created. Check your SOP file format.")
        return
    
    # Step 3: Generate embeddings
    print("Generating embeddings...")
    all_chunks_with_embeddings = embedding_generator.generate_embeddings(all_chunks)
    
    if not all_chunks_with_embeddings:
        print("Failed to generate embeddings. Check the embedding model.")
        return
    
    # Step 4: Save to vector database
    print("Saving to vector database...")
    db_manager.save_to_vector_db(all_chunks_with_embeddings)
    
    print("✅ SOP processing completed successfully!")

if __name__ == "__main__":
    main()