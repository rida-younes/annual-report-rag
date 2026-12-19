# Annual Report RAG

Annual reports are long. Hermès's 2025 Universal Registration Document runs to 524 pages, and finding one number in it means a lot of scrolling. I wanted to see if I could ask it questions in plain English instead, and get answers that point back to the exact page.

This is my first RAG (retrieval-augmented generation) project, built for learning.

## What it does

Reads the report and pulls the text out of the PDF page by page and cuts it into overlapping chunks of about 800 characters, where each chunk remembers its own page. That came to 2,992 chunks.
It turns text into meaning by converting each chunk into a vector with a small sentence-transformers model (all-MiniLM-L6-v2) and stored in ChromaDB, so search works on meaning rather than exact keywords. It then finds the right passage by pulling the 5 chunks closest to it when you ask a question. Finally, it generates a prompt instructing the LLM to answer only from that context and cite its pages.

## Try it

    pip install -r requirements.txt
    python -m src.ingest
    python -m src.rag "What was Hermès's revenue in 2025?"

## Where it stands

Ingestion and retrieval work end to end. The answering step was written for the Mistral API, but their free tier no longer includes API access, so I'm ending it here. I might come back to this if and when I get access to a paid model.