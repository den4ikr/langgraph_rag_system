from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import ChatPromptTemplate
from langchain_chroma import Chroma
from langgraph.graph import START, END, StateGraph, add_messages
from typing import TypedDict
from typing_extensions import Annotated

MODEL_NAME = 'gpt-4o-mini'
EMBEDDING_MODEL_NAME = 'text-embedding-3-small'
MESSAGE = """
Answer the question using only the provided context.
If the answer is not explicitly stated in the context,
say "I don't know."

Context:
{context}

Question:
{question}
"""

load_dotenv()

embedding_function = OpenAIEmbeddings(model=EMBEDDING_MODEL_NAME)
llm = ChatOpenAI(model=MODEL_NAME)

vectorstore = Chroma(
    embedding_function=embedding_function,
    collection_name='test_data_set',
    persist_directory='./travel_db'
)

# retriever makes a search call with parametsr and keeps the value
retriever = vectorstore.as_retriever(
    search_type='similarity',
    search_kwargs={'k': 2}
)

# template get the data from retriever (context) and question from user, with this data it formats prompt
prompt_template = ChatPromptTemplate.from_messages([('human', MESSAGE)])

class State(TypedDict):
    messages: Annotated[list, add_messages]
    documents: list
    sources: list

gr_builder = StateGraph(State)

def llm_node(state: State):
    question = state['messages'][-1].content

    context = "\n\n".join(
        doc.page_content for doc in state['documents']
    )

    prompt = prompt_template.invoke({
        'context': context,
        'question': question
    })

    response = llm.invoke(prompt)

    return {'messages': [response]}

def retriever_node(state: State):

    question = state['messages'][-1].content
    documents = retriever.invoke(question)
    sources = [doc.metadata.get('source') for doc in documents]

    return {'documents': documents, 'sources': sources}

gr_builder.add_node('llm', llm_node)
gr_builder.add_node('retriever', retriever_node)

gr_builder.add_edge(START, 'retriever')
gr_builder.add_edge('retriever', 'llm')
gr_builder.add_edge('llm', END)

graph = gr_builder.compile()


if __name__ == '__main__':
    user_question = 'Capital of france?'

    result = graph.invoke({
        'messages': [
            ('human', user_question)
        ]
    })

    print(result['messages'][-1].content)

    sources = result['sources']

    for i, source in enumerate(sources, start=1):
        print(f"\n--- Result {i} ---")
        print("Source:", source)


