import fitz
import os


def load_documents(folder):

    documents = []

    for filename in os.listdir(folder):

        path = os.path.join(folder, filename)

        if filename.endswith(".pdf"):

            pdf = fitz.open(path)

            text = ""

            for page in pdf:
                text += page.get_text() + "\n"

            documents.append({
                "text": text,
                "source": filename
            })

        elif filename.endswith(".txt"):

            with open(path, "r", encoding="utf-8") as f:

                documents.append({
                    "text": f.read(),
                    "source": filename
                })

    return documents


def split_documents(documents, chunk_size=500):

    chunks = []

    for document in documents:

        words = document["text"].split()

        for i in range(0, len(words), chunk_size):

            chunk = " ".join(
                words[i:i + chunk_size]
            )

            if chunk.strip():

                chunks.append({
                    "text": chunk,
                    "source": document["source"]
                })

    return chunks