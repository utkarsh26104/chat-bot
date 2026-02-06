from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("test.pdf")

documents = loader.load()

print(len(documents))