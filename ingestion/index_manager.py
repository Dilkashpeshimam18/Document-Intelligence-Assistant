
import json
import os


class IndexManager:

    def __init__(self, manifest_path="data/index_manifest.json"):

        self.manifest_path = manifest_path

        directory = os.path.dirname(manifest_path)

        if directory:
            os.makedirs(directory, exist_ok=True)

        if not os.path.exists(manifest_path):

            self.manifest = {
                "documents": {}
            }

            self.save_manifest()

        else:

            with open(
                self.manifest_path,
                "r",
                encoding="utf-8"
            ) as file:

                self.manifest = json.load(file)

    def save_manifest(self):

        temp_path = self.manifest_path + ".tmp"

        with open(
            temp_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.manifest,
                file,
                indent=4
            )

        os.replace(temp_path, self.manifest_path)

    def is_document_indexed(self, document_id, content_hash):

        existing_document = self.manifest["documents"].get(
            document_id
        )

        if not existing_document:
            return False

        return (
            existing_document.get("content_hash")
            == content_hash
        )

    def update_document(self, document_id, content_hash):

        self.manifest["documents"][document_id] = {
            "content_hash": content_hash
        }

        self.save_manifest()

    def remove_document(self, document_id):

        if document_id in self.manifest["documents"]:

            del self.manifest["documents"][document_id]

            self.save_manifest()

    def get_all_document_ids(self):

        return set(
            self.manifest["documents"].keys()
        )
