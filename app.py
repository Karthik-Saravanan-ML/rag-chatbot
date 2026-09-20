import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
import tempfile
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get API key from environment variable
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Page configuration
st.set_page_config(
    page_title="Document Intelligence Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Professional CSS with improved text visibility
def apply_custom_css():
    st.markdown("""
    <style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        color: #212529;
    }
    
    /* Global text color improvements */
    body, .stApp {
        color: #212529 !important;
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%);
        border-bottom: 2px solid #0066cc;
        padding: 2rem 1.5rem;
        margin-bottom: 2rem;
        border-radius: 8px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
    }
    
    .main-header h1 {
        color: #ffffff !important;
    }
    
    .main-header p {
        color: #e8f0f7 !important;
    }
    
    /* Chat messages - clean and professional */
    .stChatMessage {
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        background-color: #ffffff;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
        border: 1px solid #e0e0e0;
        color: #212529 !important;
    }
    
    /* User message */
    div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageContent"]:first-child) {
        background-color: #f5f9ff !important;
        border-left: 4px solid #0066cc !important;
        color: #212529 !important;
    }
    
    /* Assistant message */
    div[data-testid="stChatMessage"] {
        background-color: #ffffff !important;
        border-left: 4px solid #00a86b !important;
        color: #212529 !important;
    }
    
    /* Chat message text */
    .stChatMessage .stMarkdown p {
        color: #212529 !important;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #f8f9fa;
    }
    
    section[data-testid="stSidebar"] .stMarkdown, 
    section[data-testid="stSidebar"] p, 
    section[data-testid="stSidebar"] div, 
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label {
        color: #212529 !important;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #0066cc;
        color: white !important;
        border: none;
        border-radius: 6px;
        padding: 0.75rem 1.5rem;
        font-weight: 500;
        font-size: 0.9rem;
        width: 100%;
        transition: background-color 0.2s;
    }
    
    .stButton > button:hover {
        background-color: #0052a3;
    }
    
    /* Input fields */
    .stTextInput > div > div > input,
    .stTextArea textarea {
        border: 1px solid #ced4da;
        border-radius: 6px;
        padding: 0.75rem;
        font-size: 0.95rem;
        color: #212529 !important;
        background-color: white !important;
    }
    
    .stTextInput > div > div > input:focus,
    .stTextArea textarea:focus {
        border-color: #0066cc;
        box-shadow: 0 0 0 2px rgba(0,102,204,0.1);
        outline: none;
    }
    
    /* File uploader */
    .uploadedFile {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 6px;
        padding: 0.75rem;
        margin: 0.5rem 0;
        color: #212529 !important;
    }
    
    /* ========== FILE UPLOADER COMPLETE LIGHT THEME FIX ========== */
    
    /* Outer container - Light background */
    section[data-testid="stFileUploader"] {
        background-color: #ffffff !important;
    }
    
    /* Label text - Dark and visible */
    section[data-testid="stFileUploader"] label {
        color: #212529 !important;
        font-weight: 500 !important;
    }
    
    /* CRITICAL: Force light background on ALL nested divs */
    section[data-testid="stFileUploader"] div,
    section[data-testid="stFileUploader"] > div,
    section[data-testid="stFileUploader"] > div > div,
    section[data-testid="stFileUploader"] > div > div > div {
        background-color: #f5f5f5 !important;
    }
    
    /* Drop zone - Light gray background with border */
    section[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
        background-color: #f5f5f5 !important;
        border: 2px dashed #adb5bd !important;
        border-radius: 8px !important;
        padding: 2rem !important;
    }
    
    /* Force light background on all base-web components */
    section[data-testid="stFileUploader"] [data-baseweb="base-input"],
    section[data-testid="stFileUploader"] [data-baseweb="file-uploader"],
    section[data-testid="stFileUploader"] [class*="st-"] {
        background-color: #f5f5f5 !important;
    }
    
    /* CRITICAL: All text elements - DARK color for visibility */
    section[data-testid="stFileUploader"] span,
    section[data-testid="stFileUploader"] p,
    section[data-testid="stFileUploader"] small,
    section[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"],
    section[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] span {
        color: #212529 !important;
        font-weight: 500 !important;
    }
    
    /* Drag and drop text - DARK and BOLD */
    section[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] span {
        color: #212529 !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
    }
    
    /* File limit text - DARK GRAY */
    section[data-testid="stFileUploader"] small {
        color: #495057 !important;
        font-weight: 500 !important;
    }
    
    /* Browse files BUTTON - Blue background with WHITE text */
    section[data-testid="stFileUploader"] button {
        background-color: #0066cc !important;
        color: #ffffff !important;
        border: none !important;
        padding: 0.6rem 1.5rem !important;
        border-radius: 6px !important;
        font-weight: 600 !important;
        font-size: 0.95rem !important;
    }
    
    /* Browse button hover */
    section[data-testid="stFileUploader"] button:hover {
        background-color: #0052a3 !important;
    }
    
    /* Force button text to WHITE */
    section[data-testid="stFileUploader"] button * {
        color: #ffffff !important;
    }
    
    /* ========== END FILE UPLOADER FIX ========== */
    
    /* Expander */
    .streamlit-expanderHeader {
        background-color: #f8f9fa;
        border-radius: 6px;
        font-weight: 500;
        font-size: 0.95rem;
        color: #212529 !important;
        border: 1px solid #ddd;
    }
    
    .streamlit-expanderContent {
        color: #212529 !important;
        background-color: white !important;
    }
    
    .streamlit-expanderContent .stMarkdown,
    .streamlit-expanderContent .stMarkdown p,
    .streamlit-expanderContent .stMarkdown div {
        color: #212529 !important;
    }
    
    /* Status indicators */
    .status-indicator {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 4px;
        font-size: 0.85rem;
        font-weight: 500;
        margin: 0.25rem 0;
        color: white !important;
    }
    
    .status-active {
        background-color: #28a745;
        border: 1px solid #218838;
        color: white !important;
    }
    
    .status-inactive {
        background-color: #6c757d;
        border: 1px solid #545b62;
        color: white !important;
    }
    
    /* Cards */
    .info-card {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
        color: #212529 !important;
    }
    
    .info-card h3 {
        color: #212529 !important;
    }
    
    .info-card p {
        color: #212529 !important;
    }
    
    /* Metrics */
    .stMetric {
        background-color: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 1.2rem;
        color: #212529 !important;
    }
    
    .stMetric label, 
    .stMetric div,
    .stMetric [data-testid="stMetricLabel"],
    .stMetric [data-testid="stMetricValue"] {
        color: #212529 !important;
    }
    
    /* Ensure all text is visible */
    .stMarkdown, 
    .stMarkdown p, 
    .stMarkdown li,
    .stMarkdown div {
        color: #212529 !important;
    }
    
    /* Titles and headers */
    h1, h2, h3, h4, h5, h6 {
        color: #212529 !important;
    }
    
    /* Caption text */
    .stCaption {
        color: #6c757d !important;
    }
    
    /* Code blocks */
    .stCodeBlock code {
        color: #212529 !important;
        background-color: #f8f9fa !important;
    }
    
    /* Chat input */
    .stChatInputContainer {
        border-top: 1px solid #e0e0e0;
        padding-top: 1rem;
    }
    
    /* Progress bar */
    .stProgress > div > div > div > div {
        background-color: #0066cc;
    }
    
    /* Info and success messages */
    .stAlert {
        color: #212529 !important;
        border-radius: 6px;
    }
    
    /* Select box */
    .stSelectbox div[data-baseweb="select"] {
        color: #212529 !important;
    }
    
    /* Radio buttons */
    .stRadio label {
        color: #212529 !important;
    }
    
    /* Checkbox */
    .stCheckbox label {
        color: #212529 !important;
    }
    
    /* Source documents styling */
    .source-preview {
        color: #212529 !important;
        background-color: #f8f9fa;
        padding: 10px;
        border-radius: 5px;
        margin: 5px 0;
        border-left: 3px solid #0066cc;
    }
    </style>
    """, unsafe_allow_html=True)

# Apply CSS
apply_custom_css()

# Check if API key is available
if not GOOGLE_API_KEY:
    st.error("""
    ## Configuration Required
    
    API key not found. Please ensure your `.env` file contains:
    
    ```
    GOOGLE_API_KEY=your_api_key_here
    ```
    
    Restart the application after adding the API key.
    """)
    st.stop()

# Professional Header with dark blue background
st.markdown("""
<div class="main-header">
    <h1 style="margin-bottom: 0.5rem; font-weight: 600;">Document Intelligence Assistant</h1>
    <p style="margin-top: 0; font-size: 1.1rem;">AI-powered document analysis and conversation</p>
</div>
""", unsafe_allow_html=True)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "conversation_chain" not in st.session_state:
    st.session_state.conversation_chain = None
if "documents_processed" not in st.session_state:
    st.session_state.documents_processed = False

# Sidebar - Clean and professional
with st.sidebar:
    st.markdown("### Document Management")
    
    # File upload
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
        help="Supported formats: PDF, TXT, DOCX"
    )
    
    # File list
    if uploaded_files:
        st.markdown("**Selected files:**")
        for file in uploaded_files:
            file_size = len(file.getvalue()) / 1024
            st.markdown(f"""
            <div class="uploadedFile">
                <div style="font-weight: 500; color: #212529;">{file.name}</div>
                <div style="font-size: 0.85rem; color: #6c757d; margin-top: 4px;">
                    {file_size:.1f} KB • {file.type.split('/')[-1].upper()}
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    # Process button
    st.markdown("---")
    process_button = st.button("Process Documents", type="primary", use_container_width=True)
    
    # System status
    st.markdown("### System Status")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="status-indicator status-active">
            API: Active
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        if uploaded_files:
            st.markdown(f"""
            <div class="status-indicator status-active">
                Files: {len(uploaded_files)}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="status-indicator status-inactive">
                Files: None
            </div>
            """, unsafe_allow_html=True)
    
    if st.session_state.documents_processed:
        st.markdown("""
        <div class="status-indicator status-active" style="margin-top: 1rem;">
            Processing: Complete
        </div>
        """, unsafe_allow_html=True)

# Cache resources
@st.cache_resource
def load_embeddings():
    """Load HuggingFace embeddings"""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )

def load_document(file):
    """Load document based on file type"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.name)[1]) as tmp_file:
        tmp_file.write(file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        if file.name.endswith('.pdf'):
            loader = PyPDFLoader(tmp_path)
        elif file.name.endswith('.txt'):
            loader = TextLoader(tmp_path, encoding='utf-8')
        elif file.name.endswith('.docx'):
            loader = Docx2txtLoader(tmp_path)
        
        documents = loader.load()
    except Exception as e:
        st.error(f"Error loading {file.name}: {str(e)}")
        documents = []
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
    
    return documents

def process_documents(files):
    """Process uploaded documents and create vector store"""
    try:
        # Load all documents
        all_documents = []
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        for i, file in enumerate(files):
            status_text.text(f"Reading {file.name}...")
            docs = load_document(file)
            all_documents.extend(docs)
            progress_bar.progress((i + 1) / len(files) * 0.4)
        
        if not all_documents:
            st.error("No documents were successfully loaded")
            return None, 0
        
        # Split documents into chunks
        status_text.text("Processing document content...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        chunks = text_splitter.split_documents(all_documents)
        progress_bar.progress(0.7)
        
        # Load embeddings
        status_text.text("Initializing embedding model...")
        embeddings = load_embeddings()
        progress_bar.progress(0.8)
        
        # Create vector store
        status_text.text("Creating search index...")
        vectorstore = FAISS.from_documents(chunks, embeddings)
        progress_bar.progress(1.0)
        status_text.text("Processing complete")
        
        return vectorstore, len(chunks)
    
    except Exception as e:
        st.error(f"Error processing documents: {str(e)}")
        return None, 0

def create_conversation_chain(vectorstore):
    """Create conversational retrieval chain"""
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.3,
            convert_system_message_to_human=True
        )
        
        memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )
        
        conversation_chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            memory=memory,
            return_source_documents=True
        )
        
        return conversation_chain
    
    except Exception as e:
        st.error(f"Error creating conversation chain: {str(e)}")
        return None

# Process documents
if process_button and uploaded_files:
    with st.spinner("Processing documents..."):
        vectorstore, num_chunks = process_documents(uploaded_files)
        
        if vectorstore:
            st.session_state.vectorstore = vectorstore
            st.session_state.conversation_chain = create_conversation_chain(vectorstore)
            
            if st.session_state.conversation_chain:
                st.session_state.documents_processed = True
                st.success(f"Successfully processed {len(uploaded_files)} documents into {num_chunks} segments.")
                st.session_state.messages = []
            else:
                st.error("Failed to initialize conversation system.")

# Main chat interface
if st.session_state.documents_processed and st.session_state.conversation_chain:
    # Chat statistics
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Documents", len(uploaded_files) if uploaded_files else 0)
    with col2:
        st.metric("Messages", len(st.session_state.messages))
    with col3:
        st.metric("Status", "Ready")
    
    st.markdown("---")

# Welcome message for first-time users
if not st.session_state.messages and not st.session_state.documents_processed:
    st.markdown("""
    <div class="info-card">
        <h3 style="margin-top: 0; color: #212529;">Welcome to Document Intelligence Assistant</h3>
        <p style="color: #212529;">To begin, upload documents using the sidebar and click <strong>Process Documents</strong>.</p>
        <p style="color: #212529;"><strong>Supported formats:</strong> PDF, TXT, DOCX</p>
        <p style="color: #212529;">Once documents are processed, you can ask questions about their content and receive AI-powered insights.</p>
        <p style="color: #212529; margin-top: 20px; padding-top: 20px; border-top: 1px solid #e0e0e0;">
            <strong>Usage tips:</strong><br>
            • Upload multiple documents for comprehensive analysis<br>
            • Ask specific questions for better answers<br>
            • Use the sample questions in the sidebar for quick insights
        </p>
    </div>
    """, unsafe_allow_html=True)

# Display chat messages
if st.session_state.messages:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show sources if available
            if "sources" in message and message["sources"]:
                with st.expander("View sources"):
                    for i, source in enumerate(message["sources"], 1):
                        st.markdown(f"**Source {i}**")
                        content_preview = source.page_content[:250] + "..." if len(source.page_content) > 250 else source.page_content
                        st.markdown(f'<div class="source-preview">{content_preview}</div>', unsafe_allow_html=True)
                        
                        if hasattr(source, 'metadata') and source.metadata:
                            source_name = source.metadata.get('source', 'Unknown')
                            page_number = source.metadata.get('page', 'N/A')
                            st.caption(f"Document: {os.path.basename(source_name)} | Page: {page_number}")
                        st.markdown("---")

# Professional chat input
if st.session_state.documents_processed and st.session_state.conversation_chain:
    prompt = st.chat_input(
        "Enter your question about the documents...",
        key="chat_input"
    )
    
    if prompt:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Generate response
        with st.spinner("Analyzing documents..."):
            try:
                response = st.session_state.conversation_chain.invoke({"question": prompt})
                answer = response["answer"]
                source_documents = response.get("source_documents", [])
                
                # Add assistant response
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_documents
                })
                st.rerun()
                
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")
else:
    if uploaded_files and not st.session_state.documents_processed:
        st.info("Documents uploaded. Click **Process Documents** in the sidebar to continue.")
    elif not uploaded_files:
        st.info("Upload documents in the sidebar to begin.")

# Sidebar controls
with st.sidebar:
    st.markdown("---")
    
    # Control buttons
    st.markdown("### Controls")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        if st.button("Reset All", use_container_width=True):
            st.session_state.messages = []
            st.session_state.vectorstore = None
            st.session_state.conversation_chain = None
            st.session_state.documents_processed = False
            st.rerun()
    
    st.markdown("---")
    
    # Document actions
    if st.session_state.documents_processed and st.session_state.conversation_chain:
        st.markdown("### Document Actions")
        
        # Summary button
        if st.button("Generate Summary", use_container_width=True):
            summary_question = "Provide a comprehensive summary of all uploaded documents, highlighting key points and main themes."
            st.session_state.messages.append({"role": "user", "content": summary_question})
            
            with st.spinner("Generating document summary..."):
                try:
                    response = st.session_state.conversation_chain.invoke({"question": summary_question})
                    answer = response["answer"]
                    source_documents = response.get("source_documents", [])
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_documents
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Unable to generate summary: {str(e)}")
        
        # Sample questions
        st.markdown("#### Sample Questions")
        
        sample_questions = [
            "What are the main topics covered?",
            "Summarize the key findings",
            "What recommendations are provided?",
            "List important dates or deadlines",
            "What are the identified risk factors?"
        ]
        
        for idx, question in enumerate(sample_questions):
            if st.button(question, key=f"sample_q_{idx}", use_container_width=True):
                # Add question to chat
                st.session_state.messages.append({"role": "user", "content": question})
                
                # Generate response
                try:
                    response = st.session_state.conversation_chain.invoke({"question": question})
                    answer = response["answer"]
                    source_documents = response.get("source_documents", [])
                    
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": source_documents
                    })
                    st.rerun()
                except Exception as e:
                    st.error(f"Error processing question: {str(e)}")
    
    # Information section
    st.markdown("---")
    st.markdown("### Information")
    
    with st.expander("How to use", expanded=False):
        st.markdown("""
        <div style="color: #212529;">
        <strong>1. Upload</strong> documents using the file uploader<br>
        <strong>2. Process</strong> documents to make them searchable<br>
        <strong>3. Ask questions</strong> about the document content<br>
        <strong>4. Review answers</strong> with source citations<br><br>
        
        <strong>Features:</strong><br>
        • Multiple document format support<br>
        • Context-aware responses<br>
        • Source referencing<br>
        • Document summarization<br>
        • Conversation memory
        </div>
        """, unsafe_allow_html=True)
    
    with st.expander("Technical details", expanded=False):
        st.markdown("""
        <div style="color: #212529;">
        <strong>Technology:</strong><br>
        • Google Gemini AI<br>
        • HuggingFace embeddings<br>
        • FAISS vector database<br>
        • LangChain framework<br><br>
        
        <strong>Document processing:</strong><br>
        • Text extraction and chunking<br>
        • Semantic search indexing<br>
        • Context preservation<br>
        • Memory management
        </div>
        """, unsafe_allow_html=True)

# Professional Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #6c757d; font-size: 0.9rem; padding: 1.5rem 0; background-color: #f8f9fa; border-radius: 8px; margin-top: 2rem;">
        <div style="font-weight: 500; margin-bottom: 0.5rem; color: #212529;">Document Intelligence Assistant</div>
        <div style="color: #6c757d; font-size: 0.85rem;">
            Secure Processing • Powered by Google Gemini AI • Professional Interface
        </div>
    </div>
    """,
    unsafe_allow_html=True
)