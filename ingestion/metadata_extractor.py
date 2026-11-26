import hashlib
import uuid

from datetime import datetime, timezone
from pathlib import Path


class MetadataExtractor:

    def extract_metadata(self, documents):

        processed_documents = []
        file_metadata_cache = {}

        for doc in documents:

            # Get original file path
            source = doc.metadata.get("source")

            if not source:
                raise ValueError("Document is missing its source metadata.")

            file_path = Path(source).resolve()

            if not file_path.is_file():
                raise FileNotFoundError(f"Source document not found: {file_path}")

            source_key = str(file_path)

            # Calculate file-level metadata only once
            if source_key not in file_metadata_cache:

                # Generate stable file-level document ID
                document_id = str(uuid.uuid5(uuid.NAMESPACE_URL, source_key))

                # Generate hash from the complete file
                file_hash = hashlib.sha256()

                with open(file_path, "rb") as file:

                    for chunk in iter(lambda: file.read(1024 * 1024), b""):
                        file_hash.update(chunk)

                content_hash = file_hash.hexdigest()

                file_metadata_cache[source_key] = {
                    "document_id": document_id,
                    "content_hash": content_hash,
                    "source": source_key,
                    "file_name": file_path.name,
                    "file_type": file_path.suffix.lower().replace(".", ""),
                    "ingested_at": datetime.now(timezone.utc).isoformat(),
                }

            # Copy file-level metadata
            metadata = doc.metadata.copy()

            metadata.update(file_metadata_cache[source_key])

            # Preserve page metadata from the original document
            doc.metadata = metadata

            processed_documents.append(doc)

        return processed_documents
