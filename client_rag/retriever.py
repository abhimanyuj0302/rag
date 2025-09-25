import os
import re
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer

# LangChain imports
from langchain_openai import AzureChatOpenAI
from langchain.schema import HumanMessage, SystemMessage
from langchain.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_community.vectorstores import Chroma
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from dotenv import load_dotenv

load_dotenv()

class SOPRetriever:
    def __init__(self, 
                 vector_db_path: str = r"D:\citius_projects\abhi_rag_project\chroma_db", 
                 collection_name: str = "sop_chunks",
                 model_name: str = 'all-MiniLM-L6-v2',
                 azure_config: Dict[str, str] = None):
        """
        Initialize the SOP Retriever with LangChain Azure OpenAI integration
        """
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        self.model_name = model_name
        self.azure_config = azure_config or {}
        
        # Initialize components
        self.client = None
        self.collection = None
        self.embedding_model = None
        self.llm = None
        
        self._initialize_components()
    
    def _initialize_components(self):
        """Initialize ChromaDB client, embedding model, and LangChain Azure OpenAI"""
        try:
            # Initialize ChromaDB client
            self.client = chromadb.PersistentClient(path=self.vector_db_path)
            
            # Get the collection
            self.collection = self.client.get_collection(name=self.collection_name)
            
            # Initialize embedding model
            self.embedding_model = SentenceTransformer(self.model_name)
            
            # Initialize Azure OpenAI LLM through LangChain
            if self._validate_azure_config():
                self.llm = AzureChatOpenAI(
                    azure_deployment=self.azure_config['deployment_name'],
                    openai_api_version=self.azure_config.get('api_version', '2024-02-01'),
                    openai_api_key=self.azure_config['api_key'],
                    azure_endpoint=self.azure_config['endpoint'],
                    temperature=0.1,
                    max_tokens=2000
                )
                
                print(f"✅ Azure OpenAI (LangChain) initialized with deployment: {self.azure_config['deployment_name']}")
            else:
                print("⚠️  Azure OpenAI configuration incomplete. LLM features disabled.")
            
            # Get collection count safely
            try:
                chunk_count = self.collection.count()
                print(f"✅ SOP Retriever initialized successfully")
                print(f"   - Database: {self.vector_db_path}")
                print(f"   - Collection: {self.collection_name}")
                print(f"   - Embedding Model: {self.model_name}")
                print(f"   - LLM Available: {self.llm is not None}")
                print(f"   - Total chunks: {chunk_count}")
            except Exception as e:
                print(f"⚠️  Could not get collection count: {e}")
                print(f"✅ SOP Retriever initialized with limited functionality")
            
        except Exception as e:
            print(f"❌ Error initializing SOP Retriever: {e}")
            raise
    
    def _validate_azure_config(self) -> bool:
        """Validate Azure OpenAI configuration"""
        required_keys = ['api_key', 'endpoint', 'deployment_name']
        missing_keys = [key for key in required_keys if not self.azure_config.get(key)]
        
        if missing_keys:
            print(f"⚠️  Missing Azure configuration keys: {missing_keys}")
            return False
        return True
    
    def query(self, 
              query_text: str, 
              n_results: int = 10,  # Increased default results
              filter_by: Optional[Dict] = None,
              score_threshold: float = 0.3) -> List[Dict[str, Any]]:  # Lowered threshold
        """
        Query the SOP database with improved retrieval
        """
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query_text])[0].tolist()
            
            # Prepare query parameters
            query_params = {
                "query_embeddings": [query_embedding],
                "n_results": n_results,
            }
            
            # Add filters if provided
            if filter_by:
                query_params["where"] = filter_by
            
            # Execute query
            results = self.collection.query(**query_params)
            
            # Process results
            processed_results = []
            
            if results['documents'] and results['documents'][0]:
                for i, (doc, metadata, distance) in enumerate(zip(
                    results['documents'][0], 
                    results['metadatas'][0], 
                    results['distances'][0]
                )):
                    # Convert distance to similarity score (1 - normalized distance)
                    similarity_score = 1 - (distance / 2)  # Normalize to 0-1 range
                    
                    if similarity_score >= score_threshold:
                        processed_results.append({
                            'rank': i + 1,
                            'content': doc,
                            'similarity_score': round(similarity_score, 3),
                            'sop_id': metadata.get('sop_id', 'unknown'),
                            'chunk_type': metadata.get('chunk_type', 'unknown'),
                            'section': metadata.get('section', 'unknown'),
                            'chunk_id': metadata.get('chunk_id', f'chunk_{i}'),
                            'distance': round(distance, 4)
                        })
            
            return processed_results
            
        except Exception as e:
            print(f"❌ Error querying database: {e}")
            return []
    
    def ask_question(self, 
                    question: str, 
                    n_context_chunks: int = 8,  # Increased context chunks
                    temperature: float = 0.1,
                    max_tokens: int = 1500) -> Dict[str, Any]:  # Increased tokens
        """
        Ask a question using retrieved SOP context and Azure OpenAI via LangChain
        """
        if not self.llm:
            return {
                'error': 'Azure OpenAI LLM not initialized. Please check configuration.',
                'answer': None,
                'context_chunks': []
            }
        
        try:
            # Step 1: Retrieve relevant context with better filtering
            context_chunks = self.query(
                question, 
                n_results=n_context_chunks, 
                score_threshold=0.2  # Lower threshold to get more relevant content
            )
            
            # Filter to prioritize procedure and decision sections
            prioritized_chunks = []
            other_chunks = []
            
            for chunk in context_chunks:
                section = chunk.get('section', '').lower()
                if any(keyword in section for keyword in ['procedure', 'step', 'decision', 'method', 'process']):
                    prioritized_chunks.append(chunk)
                else:
                    other_chunks.append(chunk)
            
            # Combine with priority given to procedural content
            final_chunks = prioritized_chunks + other_chunks
            final_chunks = final_chunks[:n_context_chunks]  # Keep only the top N
            
            if not final_chunks:
                return {
                    'answer': "I couldn't find relevant information in the SOP database to answer your question.",
                    'context_chunks': [],
                    'sops_referenced': [],
                    'confidence': 'low'
                }
            
            # Step 2: Prepare context for LLM
            context_text = self._prepare_context_for_llm(final_chunks)
            
            # Step 3: Create enhanced system prompt
            system_message = SystemMessage(content=self._get_enhanced_system_prompt())
            human_message = HumanMessage(content=self._get_human_prompt(question, context_text))
            
            # Step 4: Call Azure OpenAI through LangChain
            response = self.llm.invoke([system_message, human_message])
            answer = response.content.strip()
            
            # Clean up redundant text in answer
            answer = self._clean_response(answer)
            
            # Step 5: Extract SOP references from answer
            referenced_sops = self._extract_sop_references(answer, final_chunks)
            
            # Step 6: Calculate confidence based on similarity scores
            avg_similarity = sum(chunk['similarity_score'] for chunk in final_chunks) / len(final_chunks)
            confidence = 'high' if avg_similarity > 0.7 else 'medium' if avg_similarity > 0.5 else 'low'
            
            return {
                'question': question,
                'answer': answer,
                'context_chunks': final_chunks,
                'sops_referenced': referenced_sops,
                'confidence': confidence,
                'average_similarity': round(avg_similarity, 3),
                'model_used': self.azure_config.get('deployment_name', 'azure-openai')
            }
            
        except Exception as e:
            return {
                'error': f"Error generating answer: {str(e)}",
                'answer': None,
                'context_chunks': []
            }
    
    def _get_enhanced_system_prompt(self) -> str:
        """Get enhanced system prompt for better medical responses"""
        return """You are an expert medical assistant specialized in Standard Operating Procedures (SOPs). 
Your role is to provide accurate, concise, and clinically relevant answers based strictly on the provided SOP documents.

CRITICAL GUIDELINES:
1. Base your answers ONLY on the provided SOP context - do not use external knowledge
2. If the context doesn't contain specific information, clearly state what is missing
3. Be precise and avoid speculation or generic medical knowledge
4. Reference specific SOP IDs and sections when providing information
5. Present information in clear, organized sections when appropriate
6. Focus on actionable clinical guidance from the SOPs
7. If procedures involve steps, present them in numbered lists
8. Highlight important warnings, contraindications, or critical decision points

IMPORTANT: Do not repeat information unnecessarily. Keep responses concise but comprehensive."""
    
    def _get_human_prompt(self, question: str, context: str) -> str:
        """Get the human prompt for the LLM"""
        return f"""Based EXCLUSIVELY on the following SOP documents, please provide a comprehensive answer to this question:

QUESTION: {question}

SOP DOCUMENTS:
{context}

Please provide a clear, organized answer focusing on:
- Specific procedures and steps mentioned in the SOPs
- Decision points and criteria outlined in the documents
- Roles and responsibilities defined in the SOPs
- Any warnings, contraindications, or special considerations

If the documents don't contain enough specific information to answer the question fully, please indicate exactly what information is missing."""
    
    def _prepare_context_for_llm(self, context_chunks: List[Dict]) -> str:
        """Prepare retrieved context for LLM consumption with better organization"""
        context_parts = []
        
        for i, chunk in enumerate(context_chunks):
            # Add emphasis to procedural content
            section = chunk.get('section', '').lower()
            emphasis = "⭐ " if any(keyword in section for keyword in ['procedure', 'step', 'decision']) else ""
            
            context_parts.append(
                f"{emphasis}[Document {i+1} - SOP: {chunk['sop_id']}, Section: {chunk['section']}, "
                f"Similarity: {chunk['similarity_score']}]\n"
                f"{chunk['content']}\n"
            )
        
        return "\n".join(context_parts)
    
    def _clean_response(self, text: str) -> str:
        """Clean up redundant text in responses"""
        # Remove common redundant patterns
        patterns = [
            r'---+\n.*?---+\n',  # Remove separator lines with text between
            r'\.\.\.\n.*?\.\.\.',  # Remove ellipsis patterns
            r'(\n.*?)\1+',  # Remove duplicate lines
        ]
        
        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.DOTALL)
        
        # Remove excessive newlines
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)
        
        return text.strip()
    
    def _extract_sop_references(self, answer: str, context_chunks: List[Dict]) -> List[str]:
        """Extract SOP IDs referenced in the answer"""
        referenced_sops = set()
        
        # Look for SOP IDs in the answer
        sop_pattern = r'SOP-[\w-]+'
        matches = re.findall(sop_pattern, answer, re.IGNORECASE)
        referenced_sops.update(matches)
        
        # Also include SOPs from high-similarity context chunks
        for chunk in context_chunks:
            if chunk['similarity_score'] > 0.5:  # Lowered threshold
                referenced_sops.add(chunk['sop_id'])
        
        return list(referenced_sops)
    
    def chat_with_sops(self, 
                      message: str, 
                      conversation_history: List[Dict] = None,
                      n_context_chunks: int = 8) -> Dict[str, Any]:
        """
        Have a conversational interaction with the SOP database
        """
        if not self.llm:
            return {
                'error': 'Azure OpenAI LLM not initialized',
                'response': None,
                'conversation_history': conversation_history or []
            }
        
        try:
            # Retrieve context based on current message
            context_chunks = self.query(message, n_results=n_context_chunks, score_threshold=0.2)
            context_text = self._prepare_context_for_llm(context_chunks) if context_chunks else "No relevant SOPs found."
            
            # Prepare conversation history
            messages = []
            messages.append(SystemMessage(content=self._get_enhanced_system_prompt()))
            
            # Add conversation history if available
            if conversation_history:
                for msg in conversation_history[-4:]:  # Keep last 4 exchanges for context
                    if msg['role'] == 'user':
                        messages.append(HumanMessage(content=msg['content']))
                    else:
                        # Clean assistant responses before adding to history
                        cleaned_content = self._clean_response(msg['content'])
                        messages.append(SystemMessage(content=cleaned_content))
            
            # Add current context and message
            context_message = f"Relevant SOP Context:\n{context_text}\n\nUser Question: {message}"
            messages.append(HumanMessage(content=context_message))
            
            # Get response
            response = self.llm.invoke(messages)
            cleaned_response = self._clean_response(response.content)
            
            # Update conversation history
            updated_history = (conversation_history or []) + [
                {'role': 'user', 'content': message},
                {'role': 'assistant', 'content': cleaned_response}
            ]
            
            return {
                'response': cleaned_response,
                'conversation_history': updated_history,
                'context_chunks': context_chunks,
                'sops_referenced': self._extract_sop_references(cleaned_response, context_chunks) if context_chunks else []
            }
            
        except Exception as e:
            return {
                'error': f"Error in chat: {str(e)}",
                'response': None,
                'conversation_history': conversation_history or []
            }
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector database collection with proper error handling"""
        try:
            count = self.collection.count()
            
            # Safely get sample metadata
            sample = self.collection.peek(limit=3)  # Get more samples for better analysis
            metadata_fields = set()
            
            if sample['metadatas']:
                for metadata_list in sample['metadatas']:
                    if metadata_list:
                        for metadata in metadata_list:
                            if metadata and isinstance(metadata, dict):  # Check if it's a dictionary
                                metadata_fields.update(metadata.keys())
            
            return {
                'total_chunks': count,
                'metadata_fields': list(metadata_fields),
                'collection_name': self.collection_name,
                'database_path': self.vector_db_path,
                'llm_available': self.llm is not None
            }
            
        except Exception as e:
            # Return a proper error structure that won't cause KeyError
            return {
                'error': f'Error getting stats: {str(e)}',
                'total_chunks': 0,
                'metadata_fields': [],
                'collection_name': self.collection_name,
                'database_path': self.vector_db_path,
                'llm_available': self.llm is not None
            }

# Configuration helper
def load_azure_config() -> Dict[str, str]:
    """
    Load Azure OpenAI configuration from environment variables for LangChain
    """
    
    config = {
        'api_key': os.getenv('AZURE_OPENAI_API_KEY'),
        'endpoint': os.getenv('AZURE_OPENAI_ENDPOINT'),
        'deployment_name': os.getenv('AZURE_OPENAI_DEPLOYMENT_NAME'),
        'api_version': os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-01')
    }
    
    # Validate required configuration
    missing = [key for key, value in config.items() if not value and key in ['api_key', 'endpoint', 'deployment_name']]
    if missing:
        print(f"⚠️  Missing Azure OpenAI configuration: {missing}")
        print("   Please set the required environment variables.")
        return {}
    
    return config

# Enhanced testing function
def test_retriever_functionality():
    """Test the retriever with various query types"""
    
    # Load Azure configuration
    azure_config = load_azure_config()
    
    if not azure_config:
        print("❌ Azure configuration not found. Please check your .env file.")
        return
    
    # Initialize retriever
    try:
        retriever = SOPRetriever(azure_config=azure_config)
    except Exception as e:
        print(f"❌ Failed to initialize SOP Retriever: {e}")
        return
    
    # Test different types of queries
    test_queries = [
        {
            "question": "How to prep a patient for MRI with contrast?",
            "type": "procedural"
        }
    ]
    
    for test in test_queries:
        print(f"\n🎯 Testing {test['type']} query:")
        print(f"🤔 Question: {test['question']}")
        print("=" * 80)
        
        # Get answer
        result = retriever.ask_question(test['question'], n_context_chunks=10)
        
        if result.get('error'):
            print(f"❌ Error: {result['error']}")
        else:
            print(f"✅ Answer (Confidence: {result['confidence'].upper()}):")
            print(f"{result['answer']}")
            
            if result['context_chunks']:
                print(f"\n📊 Retrieval Analysis:")
                print(f"   - Chunks retrieved: {len(result['context_chunks'])}")
                print(f"   - Average similarity: {result['average_similarity']}")
                
                # Show chunk types retrieved
                sections = [chunk.get('section', 'unknown') for chunk in result['context_chunks']]
                section_counts = {}
                for section in sections:
                    section_counts[section] = section_counts.get(section, 0) + 1
                
                print(f"   - Sections retrieved: {section_counts}")
            
            if result['sops_referenced']:
                print(f"📚 Referenced SOPs: {', '.join(result['sops_referenced'])}")
        
        print("=" * 80)

def main():
    """Enhanced main function with better testing"""
    
    # Load Azure configuration
    azure_config = load_azure_config()
    
    if not azure_config:
        print("❌ Azure configuration not found. Please check your .env file.")
        return
    
    # Initialize retriever
    try:
        retriever = SOPRetriever(azure_config=azure_config)
    except Exception as e:
        print(f"❌ Failed to initialize SOP Retriever: {e}")
        return
    
    # Get collection statistics safely
    stats = retriever.get_collection_stats()
    print("📊 Collection Statistics:")
    
    if 'error' in stats:
        print(f"   ⚠️  Note: {stats['error']}")
    
    print(f"   Total chunks: {stats['total_chunks']}")
    if stats['metadata_fields']:
        print(f"   Metadata fields: {stats['metadata_fields']}")
    print(f"   LLM Available: {stats['llm_available']}")
    
    # Run enhanced functionality tests
    test_retriever_functionality()

if __name__ == "__main__":
    main()