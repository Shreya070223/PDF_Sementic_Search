from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Read PDF
reader = PdfReader("ml.pdf")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Store extracted text
text = ""

# Extract text from all pages
for page in reader.pages:
    text += page.extract_text()

# Split text into chunks
chunks = text.split(".")

# Generate embeddings
embeddings = model.encode(chunks)

# Convert to float32 for FAISS
embeddings = np.array(embeddings).astype("float32")

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)

# Add embeddings to index
index.add(embeddings)

# Query
query = "What is Machine Learning"

# Encode query
query_embedding = model.encode([query]).astype("float32")

# Search top k results
k = 3
distances, indices = index.search(query_embedding, k)

# Print results
print("Distances:", distances)
print("Indices:", indices)

print("\nTop matching chunks:\n")

for idx in indices[0]:
    print(chunks[idx])
    print("-" * 50)