from pathlib import Path
import json
from main import graph
import pandas as pd
from ragas import  Dataset, experiment
from ragas.metrics.collections import AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness
from ragas.llms import llm_factory
from openai import AsyncOpenAI
from ragas.embeddings.base import embedding_factory
import asyncio
from ragas import experiment

csv_path = Path(__file__).parent / "data_sets" / "qa.json"
qa_df = pd.read_json(csv_path)



qa_set = [
    {
        "question": item["user_input"],
        "answer": item["reference"]
    }
    for _, item in qa_df.iterrows()
]

output_path = Path(__file__).parent / "data_sets" / "eval_results.json"

# Load cached results if the file exists
if output_path.exists():
    with open(output_path, "r", encoding="utf-8") as file:
        eval_results = json.load(file)

# Otherwise, run the whole RAG and save results
else:
    eval_results = []

    for item in qa_set:
        gr_res = graph.invoke({
            "messages": [
                ("human", item["question"])
            ]
        })

        answer = gr_res["messages"][-1].content

        retrieved_contexts = [
            doc.page_content for doc in gr_res["documents"]
        ]

        eval_results.append({
            "user_input": item["question"],
            "response": answer,
            "retrieved_contexts": retrieved_contexts,
            "reference": item["answer"],
        })

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(eval_results, file, indent=2, ensure_ascii=False)


client = AsyncOpenAI()

llm = llm_factory('gpt-4o-mini', client=client)
embeddings = embedding_factory(
    "openai",
    model="text-embedding-3-small",
    client=client
)

faithfulness = Faithfulness(llm=llm)
answer_relevancy = AnswerRelevancy(
    llm=llm,
    embeddings=embeddings
)
answer_correctness = AnswerCorrectness(
    llm=llm,
    embeddings=embeddings
)
context_precision = ContextPrecision(llm=llm)
context_recall = ContextRecall(llm=llm)

dataset = Dataset(
    name="rag_eval_results",
    backend="local/csv",
    root_dir="./evaluation/data_sets"
)

for record in eval_results:
    dataset.append(record)

dataset.save()


@experiment()
async def rag_experiment(row):

    # 1. Is the answer supported by retrieved documents?
    faithfulness_result = await faithfulness.ascore(
        user_input=row["user_input"],
        response=row["response"],
        retrieved_contexts=row["retrieved_contexts"],
    )

    # 2. Does the answer address the question?
    relevancy_result = await answer_relevancy.ascore(
        user_input=row["user_input"],
        response=row["response"],
    )

    # 3. Does the answer match the reference answer?
    correctness_result = await answer_correctness.ascore(
        user_input=row["user_input"],
        response=row["response"],
        reference=row["reference"],
    )

    # 4. Are the retrieved documents relevant to the reference?
    precision_result = await context_precision.ascore(
        user_input=row["user_input"],
        retrieved_contexts=row["retrieved_contexts"],
        reference=row["reference"],
    )

    # 5. Did retrieval find the information needed for the reference?
    recall_result = await context_recall.ascore(
        user_input=row["user_input"],
        retrieved_contexts=row["retrieved_contexts"],
        reference=row["reference"],
    )

    return {
        **row,
        "faithfulness": faithfulness_result.value,
        "answer_relevancy": relevancy_result.value,
        "answer_correctness": correctness_result.value,
        "context_precision": precision_result.value,
        "context_recall": recall_result.value,
    }


results = asyncio.run(
    rag_experiment.arun(
        dataset,
        name="budapest_rag_baseline"
    )
)

results_data = results.to_pandas().to_dict(orient="records")

from pprint import pprint
pprint(results_data)