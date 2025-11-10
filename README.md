# 🎥 YouTube LangChain QA (Local LLM + Ollama + FAISS)

This small project provides a Streamlit app that lets you ask questions about any YouTube video by
1) fetching the video's transcript,
2) splitting it into chunks,
3) embedding chunks with an Ollama-based embedder,
4) storing embeddings in FAISS, and
5) answering questions with a local Ollama LLM via LangChain.
