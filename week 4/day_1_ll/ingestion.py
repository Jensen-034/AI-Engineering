from llama_index.core import SimpleDirectoryReader

# Load all documents from directory
reader = SimpleDirectoryReader(
    input_dir="./documents"
)

documents = reader.load_data()

print("Total documents:", len(documents))

for doc in documents:
    print("\nDocument ID:", doc.id_)
    print("Metadata:", doc.metadata)
    print("Content:", doc.text[:100])
from llama_index.core.node_parser import SentenceSplitter

parser = SentenceSplitter(
    chunk_size=100,
    chunk_overlap=20
)

nodes = parser.get_nodes_from_documents(documents)

print("\nTotal Nodes:", len(nodes))

for i, node in enumerate(nodes):
    print(f"\nNode {i+1}")
    print("Node ID:", node.id_)
    print("Source:", node.metadata.get("file_name"))
    print("Content:", node.text)