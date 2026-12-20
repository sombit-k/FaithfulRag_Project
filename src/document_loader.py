
import os
import csv
import fitz


def load_documents(data_dir="data"):

    documents = []

    manifest_path = os.path.join(
        data_dir,
        "metadata",
        "source_manifest.csv"
    )

    with open(
        manifest_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            file_path = os.path.join(
                data_dir,
                row["file"].replace("/", os.sep)
            )

            if not os.path.exists(file_path):
                print("Missing document:", file_path)
                continue

            text = ""

            if file_path.endswith(".pdf"):

                pdf = fitz.open(file_path)

                for page in pdf:
                    text += page.get_text() + "\n"

                pdf.close()

            else:

                with open(
                    file_path,
                    "r",
                    encoding="utf-8"
                ) as document_file:

                    text = document_file.read()

            documents.append({
                "text": text,
                "source": os.path.basename(file_path),
                "document_id": row["document_id"],
                "publisher": row["publisher"],
                "publication_date": row["publication_date"],
                "reference_period": row["reference_period"],
                "status": row["status"],
                "source_url": row["source_url"],
                "provenance_notes": row["provenance_notes"],
                "source_family": row["source_family"],
                "supersedes": row["supersedes"]
            })

    return documents


def split_documents(documents, chunk_size=500):

    chunks = []

    for document in documents:

        words = document["text"].split()

        for i in range(0, len(words), chunk_size):

            chunk_text = " ".join(
                words[i:i + chunk_size]
            )

            if chunk_text.strip():

                chunks.append({

                    "text": chunk_text,

                    "source": document["source"],

                    "document_id": document["document_id"],

                    "publisher": document["publisher"],

                    "publication_date": document["publication_date"],

                    "reference_period": document["reference_period"],

                    "status": document["status"],

                    "source_url": document["source_url"],

                    "provenance_notes": document["provenance_notes"],

                    "source_family": document["source_family"],

                    "supersedes": document["supersedes"]

                })

    return chunks
