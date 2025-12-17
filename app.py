import yaml
import mlflow
import streamlit as st
import threading
from retrieval import retrieve_documents
from llm_model import generate_response, generate_response_stream
from mlflow_logger import log_to_mlflow
from config_loader import config


mlflow.set_experiment(config["mlflow"]["experiment_name"])

# Keep track of background threads
background_threads = []

def build_conversation_history(messages):
    """Build conversation history string from messages for context"""
    if not messages:
        return ""
    
    history = "Previous Conversation:\n"
    for msg in messages[-6:]:  # Keep last 6 messages (3 Q&A pairs)
        role = "User" if msg["role"] == "user" else "Assistant"
        history += f"{role}: {msg['content']}\n"
    history += "\n"
    return history

@mlflow.trace
def process_query(user_input, stream=False, conversation_messages=None):
    # Build conversation context from previous messages
    conversation_context = ""
    if conversation_messages:
        conversation_context = build_conversation_history(conversation_messages)
    
    # Retrieve documents
    context, cosine_score, retrieved_docs_with_scores, top_doc = retrieve_documents(user_input)
    
    if top_doc.metadata["source"] == "00-Sports-Articles/vulgar.txt":
        result = {"response": "no comment"}
        prompt = f"{conversation_context}Question: {user_input}"
        return result, context, cosine_score, retrieved_docs_with_scores, prompt, top_doc, None
    else:
        # Construct the full prompt with conversation history
        if cosine_score <= config["score"]["thresold"]:
            prompt = f"{conversation_context}Context: {context}\n\nQuestion: {user_input}"
        else:
            prompt = f"{conversation_context}Question: {user_input}"

        if stream:
            # Return the generator for streaming
            stream_generator = generate_response_stream(prompt)
            # For MLflow logging later
            result = {"response": ""}  # Will be filled during streaming
            return result, context, cosine_score, retrieved_docs_with_scores, prompt, top_doc, stream_generator
        else:
            # Query Llama 3.2 with retrieved context (non-streaming)
            result = generate_response(prompt)
            return result, context, cosine_score, retrieved_docs_with_scores, prompt, top_doc, None

# Streamlit UI
st.title("🔍 RAG Explorer")

# Initialize session state for conversation history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Create a container for chat
chat_container = st.container()

# Create a container for the input field at the bottom
input_container = st.container()

# Display chat history and responses
with chat_container:
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            
    # If there are messages, show the document details in an expander
    if st.session_state.messages and len(st.session_state.messages) > 1:
        with st.expander("View Retrieved Documents"):
            st.subheader("📜 Top Retrieved Document Snippet:")
            if "last_context" in st.session_state:
                st.write(st.session_state.last_context[:500])
            
            st.subheader("🔢 Similarity Score (Top Match):")
            if "last_cosine_score" in st.session_state:
                st.write(round(st.session_state.last_cosine_score, 4))
            
            # Show retrieved documents
            if "last_docs" in st.session_state and st.session_state.last_docs:
                st.subheader("📚 Retrieved Documents and Scores:")
                for i, (doc, score) in enumerate(st.session_state.last_docs, 1):
                    doc_name = doc.metadata.get("source", "Unknown File")
                    st.write(f"{i}. **Doc:** {doc_name[:50]}... | **Score:** {round(score, 4)}")
            else:
                st.warning("⚠️ No relevant document found.")

# Input at the bottom
with input_container:
    # Initialize key for text input if not exists
    if "text_input_key" not in st.session_state:
        st.session_state.text_input_key = 0
    
    user_input = st.text_input("💬 Ask Your question:", "", key=f"user_input_{st.session_state.text_input_key}")
    col1, col2 = st.columns([4,1])
    with col2:
        submit_button = st.button("Submit")

# Process the input
if submit_button and user_input.strip():
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": user_input})
    
    # Display assistant message placeholder
    with chat_container:
        with st.chat_message("assistant"):
            # Create an empty container for streaming text
            message_placeholder = st.empty()
            full_response = ""
            
            with mlflow.start_run() as active_run:
                run_id = active_run.info.run_id

                # Process query with streaming enabled and conversation history
                result, context, cosine_score, retrieved_docs_with_scores, prompt, top_doc, stream_generator = process_query(user_input, stream=True, conversation_messages=st.session_state.messages)
                
                # Save context for the expander
                st.session_state.last_context = context
                st.session_state.last_cosine_score = cosine_score
                st.session_state.last_docs = retrieved_docs_with_scores
                
                # If streaming is available (non-vulgar content)
                if stream_generator:
                    # Stream the response
                    for token in stream_generator:
                        full_response += token
                        message_placeholder.markdown(full_response)
                    
                    # Update result for MLflow logging
                    result["response"] = full_response
                else:
                    # Display non-streaming response
                    message_placeholder.markdown(result["response"])
                
                # Add assistant message to chat history
                st.session_state.messages.append({"role": "assistant", "content": result["response"]})
                
                # Log asynchronously
                thread = threading.Thread(
                    target=log_to_mlflow, 
                    args=(run_id, user_input, prompt, result, [top_doc] if top_doc else [], cosine_score, st.session_state.messages)
                )
                thread.daemon = True
                thread.start()
                background_threads.append(thread)
    
    # Clear the input field by incrementing the key
    st.session_state.text_input_key += 1
    st.rerun()