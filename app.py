import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain.prompts import PromptTemplate
from langchain.schema.runnable import RunnablePassthrough, RunnableLambda, RunnableParallel
from langchain.schema.output_parser import StrOutputParser

# ==============================
# 🎬 APP TITLE
# ==============================
st.set_page_config(page_title="🎥 YouTube LangChain QA", layout="wide")
st.title("🎥 Ask Questions About Any YouTube Video (Local LLM + LangChain + FAISS)")

# ==============================
# 📥 INPUT: YOUTUBE URL
# ==============================
url = st.text_input("Enter YouTube Video URL:", placeholder="https://www.youtube.com/watch?v=TKCMw0utiak")

if url:
    video_id = url.split("v=")[-1].split("&")[0]  # Extract video ID safely
    st.write(f"Fetching transcript for **Video ID:** {video_id}...")

    try:
        transcript = YouTubeTranscriptApi().fetch(video_id, languages=['en', 'en-US', 'en-IN'])
        full_text = " ".join([snippet.text for snippet in transcript])
        st.success("✅ Transcript fetched successfully!")

        # ==============================
        # ✂️ SPLIT INTO CHUNKS
        # ==============================
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([full_text])
        st.write(f"📄 Split into {len(chunks)} chunks for embedding.")

        # ==============================
        # 🧠 EMBEDDINGS + VECTOR STORE
        # ==============================
        embeddings = OllamaEmbeddings(model="llama3.2:3b")
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

        # ==============================
        # 🧩 PROMPT TEMPLATE
        # ==============================
        prompt = PromptTemplate(
            template="""
You are an AI assistant helping to answer questions based on the provided YouTube video transcript excerpts.
If the answer is not contained within the excerpts, respond with "I don't know."

{context}
Question: {question}
""",
            input_variables=["context", "question"],
        )

        # ==============================
        # ⚙️ BUILD CHAINS
        # ==============================
        def format_docs(retrieved_docs):
            return "\n\n".join([doc.page_content for doc in retrieved_docs])

        llm = ChatOllama(model="llama3.2:3b", base_url="http://localhost:11434")

        parallel_chain = RunnableParallel({
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough()
        })

        parser = StrOutputParser()
        main_chain = parallel_chain | prompt | llm | parser

        # ==============================
        # 💬 ASK QUESTIONS
        # ==============================
        question = st.text_input("Ask a question about the video:")
        if question:
            with st.spinner("🧠 Thinking..."):
                answer = main_chain.invoke(question)
            st.markdown(f"### 💡 Answer:\n{answer}")

    except Exception as e:
        st.error(f"❌ Error: {e}")
