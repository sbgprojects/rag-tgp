from typing import Optional
import logging
import os
from dotenv import load_dotenv
import gradio as gr
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from index_documents import index_all_documents

# ---------- CONFIG ----------
load_dotenv()
CHROMA_DIR = "./chroma_db"
# Default chat model; allow override via env var OPENAI_MODEL
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-5-mini")
# ----------------------------


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)
logger = logging.getLogger(__name__)


def _get_embedding_model():
    """Initialize and return the embedding model with error handling and optimized settings."""
    try:
        return OpenAIEmbeddings(
            model="text-embedding-3-large",
            chunk_size=50,  # Process 50 documents at a time
            max_retries=5,  # More retries for reliability
            request_timeout=30,  # 30 second timeout
            show_progress_bar=True,
            # Remove batch_size from model_kwargs as it's not a valid parameter
            # for the OpenAI embeddings API
        )
    except Exception as e:
        logger.error(f"Failed to initialize embedding model: {str(e)}")
        logger.error(
            "Please check your OpenAI API key and internet connection.")
        raise RuntimeError(f"Failed to initialize embedding model: {str(e)}")


def load_vector_store() -> Chroma:
    """
    Load the existing Chroma index or create a new one if not found.
    Returns:
        Chroma: The loaded or newly created Chroma vector store
    """
    def _has_valid_chroma_dir(persist_dir: str) -> bool:
        try:
            if not os.path.isdir(persist_dir):
                logger.debug(f"Chroma directory not found: {persist_dir}")
                return False

            sqlite_path = os.path.join(persist_dir, "chroma.sqlite3")
            if not os.path.isfile(sqlite_path):
                logger.debug(f"SQLite database not found: {sqlite_path}")
                return False

            if os.path.getsize(sqlite_path) == 0:
                logger.warning(f"SQLite database is empty: {sqlite_path}")
                return False

            return True

        except Exception as e:
            logger.error(
                f"Error checking Chroma directory: {str(e)}", exc_info=True)
            return False

    try:
        # Initialize embeddings
        embeddings = _get_embedding_model()

        # Check if we should use existing index
        if not _has_valid_chroma_dir(CHROMA_DIR):
            logger.info("No valid Chroma index found. Building new index...")
            vectordb = index_all_documents()
            if vectordb is None:
                raise RuntimeError("Failed to build new vector store")
            return vectordb

        logger.info(f"Loading Chroma index from {CHROMA_DIR}")

        # Try to load existing index
        try:
            vectordb = Chroma(
                persist_directory=CHROMA_DIR,
                embedding_function=embeddings,
                collection_metadata={"hnsw:space": "cosine"}
            )

            # Verify the collection is valid and has documents
            if not hasattr(vectordb, '_collection') or vectordb._collection is None:
                logger.warning("Chroma collection is invalid or empty")
                raise ValueError("Invalid Chroma collection")

            doc_count = vectordb._collection.count()
            logger.info(
                f"Successfully loaded Chroma index with {doc_count} documents")

            if doc_count == 0:
                logger.warning("Chroma index is empty. Rebuilding...")
                vectordb = index_all_documents()
                if vectordb is None:
                    raise RuntimeError("Failed to rebuild vector store")
                return vectordb

            return vectordb

        except Exception as e:
            logger.error(
                f"Failed to load Chroma index: {str(e)}", exc_info=True)
            logger.info("Attempting to rebuild index...")
            vectordb = index_all_documents()
            if vectordb is None:
                raise RuntimeError(
                    "Failed to rebuild vector store after load failure")
            return vectordb

    except Exception as e:
        logger.critical(
            f"Critical error in load_vector_store: {str(e)}", exc_info=True)
        raise RuntimeError(f"Failed to initialize vector store: {str(e)}")


def format_sources(docs: list) -> str:
    """Format source documents for display."""
    if not docs:
        return "No sources found."

    source_counts = {}
    for doc in docs:
        source = doc.metadata.get('source', 'Unknown')
        source_counts[source] = source_counts.get(source, 0) + 1

    return ", ".join([f"{src} ({count} refs)" for src, count in source_counts.items()])


def create_qa_chain(vectordb):
    """
    Create an enhanced Retrieval-Augmented QA chain with better context handling.
    """
    # Enhanced retriever with ChromaDB-compatible parameters
    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 6  # Number of documents to retrieve
            # Removed score_threshold as it's not supported in direct query
            # Removed filter as it was causing issues
        }
    )

    template = """You are an expert assistant for company data analysis. Use the following pieces of context to answer the question at the end.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    
    Context information is below.
    ---------------------
    {context}
    ---------------------
    
    Based on the above context, answer the following question in detail. 
    If the context is not enough to answer then, say "I don't have enough information to answer this question."
    
    Question: {question}
    
    Provide a detailed answer, including any relevant numbers, dates, or specific details from the context.
    If the question requires comparing multiple pieces of information, analyze them together.
    
    Answer:"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    # Configure the model with essential parameters only
    llm = ChatOpenAI(
        model=MODEL_NAME,
        max_tokens=2000,  # Maximum length of the response
        request_timeout=45,  # Request timeout in seconds
        max_retries=3  # Number of retries on failure
    )

    # Create the QA chain with streaming
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )

    return qa_chain


# ---------- MAIN CHAT FUNCTION ----------
def chat(query, history):
    # Skip if query is empty or only whitespace
    if not query or not query.strip():
        return "", history, gr.update(interactive=True), gr.update(visible=False)

    # Add user message to history
    history.append({"role": "user", "content": query})
    
    # Add empty assistant response
    history.append({"role": "assistant", "content": ""})

    # Disable the send button and hide empty state immediately when processing starts
    yield "", history, gr.update(interactive=False), gr.update(visible=False)

    try:
        # Show processing message
        history[-1]["content"] = "Processing..."
        yield "", history, gr.update(interactive=False), gr.update(visible=False)

        # Get the response from the QA chain
        result = qa_chain({"query": query})
        full_response = result["result"]

        # Add sources if available
        if "source_documents" in result and result["source_documents"]:
            sources = format_sources(result["source_documents"])
            full_response = f"{full_response}\n\n📚 **Sources:** {sources}"

        # Update history with the actual response
        history[-1]["content"] = full_response

        # Final update with complete response (keep send button disabled)
        yield "", history, gr.update(interactive=False), gr.update(visible=False)

    except Exception as e:
        # Set error message
        error_msg = f"Sorry, I encountered an error: {str(e)[:200]}"
        if history and len(history) > 0 and isinstance(history[-1], dict) and "content" in history[-1]:
            history[-1]["content"] = error_msg
        elif history and len(history) > 0 and isinstance(history[-1], str):
            history[-1] = error_msg
        print(f"Error in chat: {str(e)}")
        yield "", history, gr.update(interactive=True), gr.update(visible=False)


def initialize_application():
    """Initialize the application with proper error handling."""
    try:
        logger.info("Starting application initialization...")

        # Initialize vector store
        logger.info("Loading vector store...")
        vectordb = load_vector_store()

        # Create QA chain
        logger.info("Creating QA chain...")
        qa_chain = create_qa_chain(vectordb)

        logger.info("Application initialized successfully")
        return vectordb, qa_chain

    except Exception as e:
        logger.critical(
            f"Failed to initialize application: {str(e)}", exc_info=True)
        raise


# ---------- APP SETUP ----------
if __name__ == "__main__":
    try:
        # Initialize the application
        vectordb, qa_chain = initialize_application()

        # Custom CSS for a clean, minimal UI
        custom_css = """
         @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
         
         :root {
            --primary-color: #3b82f6;
            --bg-color: #ffffff;
            --text-color: #1f2937;
            --border-color: #e5e7eb;
            --user-bg: #f9fafb;
            --assistant-bg: #ffffff;
         }
         
         body, .gradio-container, .markdown, .textbox, .label, .button, .chatbot, .prose {
            font-family: 'Inter', sans-serif !important;
            color: var(--text-color);
         }
         
         .gradio-container {
            width: 100% !important;
            max-width: 900px !important;
            margin: 0 auto !important;
            padding: 0 !important;
            height: 100vh;
            display: flex;
            flex-direction: column;
         }
         
         .chat-container {
            display: flex;
            flex-direction: column;
            height: 90vh;
            width: 100% !important;
            max-width: 900px !important;
            margin: 0 auto;
            background: var(--bg-color);
            box-sizing: border-box;
         }
         
         .chat-area {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
            margin: 0;
         }
         
         .chatbot {
            min-height: calc(100vh - 200px) !important;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            width: 100% !important;
            max-width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
         }
         
         .chatbot .message {
            padding: 16px 0;
            border-bottom: 1px solid var(--border-color);
            margin: 0 -20px;
            padding: 16px 20px;
         }
         
         /* Style for processing message */
         .chatbot .message:last-child .assistant-message {
            color: #666;
            font-style: italic;
         }
         
         .chatbot .user-message {
            background: var(--user-bg);
         }
         
         .chatbot .assistant-message {
            background: var(--assistant-bg);
         }
         
         .chatbot .message:last-child {
            border-bottom: none;
         }
         
         .chatbot .message p {
            margin: 0;
            line-height: 1.6;
         }
         
         .chatbot .message pre {
            background: #f3f4f6;
            padding: 12px;
            border-radius: 6px;
            overflow-x: auto;
            font-size: 0.9em;
         }
         
         .input-container {
            position: relative;
            padding: 0;
            background: transparent;
            width: 100%;
            max-width: 100%;
            box-sizing: border-box;
            margin: 0;
            flex: 0 0 auto;
            flex-grow: initial !important;
            flex-shrink: 0 !important;
         }
         
         #chat-input {
            padding: 0px !important;
         }
         
         textarea {
            overflow: hidden !important;
            border:1px solid #ddd !important;
         }
         
         .input-box {
            display: flex;
            gap: 8px;
            width: 100%;
            max-width: 100%;
            margin: 0;
            position: relative;
            align-items: center;
         }
         
         .textbox {
            flex: 1 1 auto;
            min-width: 0;
            margin: 0 !important;
            width: 100%;
         }
         
         .textbox textarea {
            width: 100% !important;
            height: 40px !important;
            min-height: 40px !important;
            max-height: 40px !important;
            padding: 8px 12px !important;
            border: 1px solid var(--border-color) !important;
            border-radius: 8px !important;
            background: white !important;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05) !important;
            resize: none !important;
            font-size: 14px !important;
            line-height: 1.5 !important;
            margin: 0 !important;
            transition: all 0.2s ease !important;
            box-sizing: border-box !important;
            overflow: hidden !important;
            -ms-overflow-style: none !important;  /* IE and Edge */
            scrollbar-width: none !important;  /* Firefox */
         }
         
         /* Hide scrollbar for Chrome, Safari and Opera */
         .textbox textarea::-webkit-scrollbar {
            display: none !important;
         }
         
         .textbox textarea:focus {
            outline: none !important;
            border-color: var(--primary-color) !important;
            box-shadow: 0 0 0 1px var(--primary-color) !important;
         }
         
         .button {
            height: 40px !important;
            min-width: 80px !important;
            padding: 0 16px !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 14px !important;
            transition: all 0.2s ease !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            margin: 0 !important;
         }
         
         .button.primary {
            background: var(--primary-color) !important;
            color: white !important;
            border: none !important;
         }
         
         .button.primary:disabled {
            opacity: 0.7 !important;
            cursor: not-allowed !important;
         }
         
         .header {
            text-align: center;
            padding: 20px 24px;
            border-bottom: 1px solid var(--border-color);
            background: var(--bg-color);
            position: sticky;
            top: 0;
            z-index: 10;
            flex: 0 0 auto;
            flex-grow: initial !important;
            flex-shrink: 0 !important;
         }
         
         .header h1 {
            margin: 0;
            font-size: 20px;
            font-weight: 600;
            color: var(--text-color);
         }
         
         .header p {
            margin: 8px 0 0;
            color: #6b7280;
            font-size: 14px;
         }
         
         .empty-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            height: 60vh;
            text-align: center;
            padding: 20px;
            color: #6b7280;
         }
         
         .empty-state h2 {
            font-size: 20px;
            font-weight: 600;
            margin: 16px 0 8px;
            color: var(--text-color);
         }
         
         .empty-state p {
            max-width: 500px;
            margin: 0 auto;
            line-height: 1.5;
         }
         """

        # Create the Gradio interface
        with gr.Blocks(
            theme=gr.themes.Soft(
                primary_hue="blue",
                secondary_hue="gray",
                neutral_hue="slate",
                spacing_size="sm",
                radius_size="md",
                text_size="md",
            ),
            title="Chat with Documents",
            css=custom_css
        ) as demo:
            # Main container
            with gr.Column(elem_classes=["chat-container"]):
                # Header
                with gr.Column(elem_classes="header"):
                    gr.Markdown("# Chat with Your Documents")

                # Chat area with empty state
                with gr.Column(elem_classes=["chat-area"]):
                    chatbot = gr.Chatbot(
                        elem_id="chatbot",
                        show_label=False,
                        avatar_images=(None, (None, "🤖")),
                        show_copy_button=True,
                        height="auto",
                        container=False,
                        type="messages"  # Use the new messages format
                    )

                    # Empty state
                    with gr.Column(visible=True, elem_classes=["empty-state"]) as empty_state:
                        gr.Markdown("💡")
                        gr.Markdown("## How can I help you today?")
                        gr.Markdown(
                            "Ask me anything about your company's internal documents and I'll do my best to help you find the information you need.")

                # Input area
                with gr.Column(elem_classes=["input-container"]):
                    with gr.Row(variant="default"):
                        msg = gr.Textbox(
                            placeholder="Message...",
                            show_label=False,
                            autofocus=True,
                            max_lines=5,
                            min_width=0,
                            elem_id="chat-input"
                        )
                        with gr.Column(scale=0, min_width="auto"):
                            send_btn = gr.Button(
                                "Send",
                                variant="primary",
                                elem_classes=["button", "primary"],
                                size="sm",
                                min_width="100px",
                                interactive=False  # Disable by default
                            )

            # State to track if chat has started
            chat_started = gr.State(False)

            def on_chat_start(history, started):
                if not started and len(history) > 0:
                    return True
                return started

            def toggle_send_button(text):
                # Disable the button if text is empty or only whitespace
                return gr.update(interactive=bool(text and text.strip()))

            # Update empty state visibility
            def update_ui(history, started):
                has_messages = len(history) > 0
                return {
                    empty_state: gr.update(visible=not has_messages),
                    chat_started: has_messages or started
                }

            # Connect the send button and Enter key to the chat function
            response = send_btn.click(
                fn=chat,
                inputs=[msg, chatbot],
                outputs=[msg, chatbot, send_btn, empty_state],
                api_name="chat",
                show_progress=False
            ).then(
                fn=update_ui,
                inputs=[chatbot, chat_started],
                outputs=[empty_state, chat_started],
                queue=False
            )

            # Also trigger on Enter key
            msg.submit(
                fn=chat,
                inputs=[msg, chatbot],
                outputs=[msg, chatbot, send_btn, empty_state],
                queue=True,
                show_progress=False
            ).then(
                fn=update_ui,
                inputs=[chatbot, chat_started],
                outputs=[empty_state, chat_started],
                queue=False
            )

            # Track chat start
            chatbot.change(
                fn=on_chat_start,
                inputs=[chatbot, chat_started],
                outputs=[chat_started],
                queue=False
            )

            # Enable/disable send button based on input
            msg.change(
                fn=toggle_send_button,
                inputs=[msg],
                outputs=[send_btn],
                queue=False
            )

            # Also check on input for real-time updates
            msg.input(
                fn=toggle_send_button,
                inputs=[msg],
                outputs=[send_btn],
                queue=False
            )
            
            # Initial state - disable send button by default
            # The button's initial state is already set to interactive=False in its definition

            # Launch the Gradio interface
            demo.launch(share=False, server_name="0.0.0.0", server_port=7860)

    except Exception as e:
        logger.critical(f"Fatal error in application: {str(e)}", exc_info=True)
        print(f"\n❌ Application failed to start. Please check app.log for details.")
        if "OPENAI_API_KEY" not in os.environ:
            print("⚠️  OPENAI_API_KEY environment variable is not set")
            print("Key is not set")
        raise
