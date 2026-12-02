from langchain_community.document_loaders import UnstructuredMarkdownLoader
import chromadb
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

EMBEDDING_MODEL_NAME = 'text-embedding-3-small'

# init env
load_dotenv()

# init db
db = chromadb.PersistentClient('./travel_db')

# file loaders
attractions_loader = UnstructuredMarkdownLoader('data/attractions.md')
transport_loader = UnstructuredMarkdownLoader('data/transport.md')
travel_tips_loader = UnstructuredMarkdownLoader('data/travel_tips.md')

# load the files content
attraction_data = attractions_loader.load()
transport_data = transport_loader.load()
travel_tips_data = travel_tips_loader.load()

# text splitter
rc_splitter = RecursiveCharacterTextSplitter(
    separators=['.'],
    chunk_size=500,
    chunk_overlap=100
)

all_docs = rc_splitter.split_documents(attraction_data + transport_data + travel_tips_data)

embedding_function = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)

vectorstore = Chroma.from_documents(
    documents=all_docs,
    embedding=embedding_function,
    persist_directory='./travel_db',
    collection_name='budapest_attractions'
)

