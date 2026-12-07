
"""Part D: Support Copilot and Evaluation."""

import os
import time
import json
import pandas as pd
from typing import Optional, Literal

import mock_llm
from llm_client import call_llm

from pydantic import BaseModel, Field, ValidationError
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    PydanticOutputParser
)
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.exceptions import OutputParserException
import chromadb
from chromadb.utils import embedding_functions
import re
class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
        "other"
    ]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


def your_function(prompt_value):
    """Convert LangChain messages into API messages and call the LLM."""

    messages = []

    for message in prompt_value.to_messages():
        if message.type == "system":
            role = "system"
        elif message.type == "human":
            role = "user"
        elif message.type == "ai":
            role = "assistant"
        else:
            continue

        messages.append({
            "role": role,
            "content": message.content
        })

    return call_llm(messages)


def build_classification_chains():
    """Build weak, zero-shot, and few-shot ticket classification chains."""

    weak_system = "TICKET CLASSIFIER. Classify the ticket."

    strong_system = """
TICKET CLASSIFIER

ROLE:
You are a Tata Play customer support ticket classifier.

TASK:
Classify the customer's ticket into exactly one category.

ALLOWED LABELS:
billing
signal
plan_change
cancellation

Return only the label.
Do not explain your answer.
Do not create new labels.
"""

    weak_prompt = ChatPromptTemplate.from_messages([
        ("system", weak_system),
        ("human", "{ticket}")
    ])

    zero_prompt = ChatPromptTemplate.from_messages([
        ("system", strong_system),
        ("human", "{ticket}")
    ])

    examples = pd.read_csv("data/raw/few_shot_examples.csv")

    example_text = "\n\n".join(
        f"Ticket: {row['text']}\nLabel: {row['label']}"
        for _, row in examples.iterrows()
    )

    few_shot_system = strong_system + "\n\nEXAMPLES:\n" + example_text

    few_prompt = ChatPromptTemplate.from_messages([
        ("system", few_shot_system),
        ("human", "{ticket}")
    ])

    weak_chain = weak_prompt | your_function | StrOutputParser()
    zero_chain = zero_prompt | your_function | StrOutputParser()
    few_chain = few_prompt | your_function | StrOutputParser()

    return weak_chain, zero_chain, few_chain


def run_task2():
    """Evaluate weak, zero-shot, and few-shot ticket classification."""

    tickets = pd.read_csv("data/raw/tickets.csv")
    tickets = tickets[tickets["text"] != "..."].copy()

    weak_chain, zero_chain, few_chain = build_classification_chains()

    predictions = {
        "weak": [],
        "zero_shot": [],
        "few_shot": []
    }

    chains = {
        "weak": weak_chain,
        "zero_shot": zero_chain,
        "few_shot": few_chain
    }

    for name, chain in chains.items():
        print(f"\nRunning {name} classification...")

        mock_llm.reset()

        import llm_client
        llm_client.RECOVERED_RATE_LIMITS = 0

        for _, row in tickets.iterrows():
            result = chain.invoke({"ticket": row["text"]})
            predictions[name].append(result.strip())

        print("Recovered rate limits:",
              llm_client.RECOVERED_RATE_LIMITS)

    results = pd.DataFrame({
        "ticket_id": tickets["ticket_id"].values,
        "true_category": tickets["true_category"].values,
        "zero_shot": predictions["zero_shot"],
        "few_shot": predictions["few_shot"]
    })

    os.makedirs("outputs", exist_ok=True)
    results.to_csv("outputs/ticket_classification.csv", index=False)

    print("\nCLASSIFICATION RESULTS")

    for name in ["weak", "zero_shot", "few_shot"]:
        valid = sum(
            prediction in mock_llm.LABELS
            for prediction in predictions[name]
        )

        correct = sum(
            prediction == actual
            for prediction, actual in zip(
                predictions[name], tickets["true_category"]
            )
        )

        accuracy = correct / len(tickets) * 100

        print(f"\n{name.upper()}")
        print("Valid labels:", valid, "/", len(tickets))
        print("Correct predictions:", correct, "/", len(tickets))
        print(f"Accuracy: {accuracy:.2f}%")

    print("\nSaved: outputs/ticket_classification.csv")



def test_ticket_record():
    print("\nTEST 1: Valid ticket")

    record = TicketRecord(
        subscriber_id="TP01253",
        category="billing",
        urgency="3",
        wants_refund=True
    )

    print(record)
    print("Urgency type:", type(record.urgency).__name__)

    print("\nTEST 2: Invalid urgency")

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="billing",
            urgency=9,
            wants_refund=True
        )
    except ValidationError as e:
        for error in e.errors():
            print("Field:", error["loc"][0])
            print("Error type:", error["type"])

    print("\nTEST 3: Invalid category")

    try:
        TicketRecord(
            subscriber_id="TP01253",
            category="refund",
            urgency=3,
            wants_refund=True
        )
    except ValidationError as e:
        for error in e.errors():
            print("Field:", error["loc"][0])
            print("Error type:", error["type"])
           
def build_extraction_chain():
    """Build a structured ticket extraction chain."""

    parser = PydanticOutputParser(pydantic_object=TicketRecord)

    system_prompt = """
TICKET EXTRACTOR

You extract structured information from Tata Play customer support tickets.

Rules:
- Extract the subscriber ID if available. Otherwise use null.
- Select the correct category.
- Categories must be billing, signal, plan_change, cancellation, or other.
- Urgency must be an integer from 1 to 5.
- Set wants_refund to true only when the customer requests a refund.
- Do not invent information.

{format_instructions}
"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{ticket}")
    ])

    prompt = prompt.partial(
        format_instructions=parser.get_format_instructions()
    )

    return prompt, parser
def extract_ticket_with_retry(ticket, max_retries=2):
    """Extract ticket details and retry if parsing fails."""

    prompt, parser = build_extraction_chain()
    messages = prompt.format_messages(ticket=ticket)

    for attempt in range(max_retries + 1):
        raw = your_function(ChatPromptValue(messages=messages))

        try:
            record = parser.parse(raw)
            return record, attempt + 1, "valid"

        except OutputParserException as error:
            if attempt == max_retries:
                return None, attempt + 1, "manual_review"

            messages.append(AIMessage(content=raw))
            messages.append(
                HumanMessage(
                    content=(
                        f"VALIDATION ERROR: {error}\n"
                        "Please correct the response and return only valid JSON "
                        "matching the required schema."
                    )
                )
            )

# ==========================================
# PART D - TASK 4: RAG
# ==========================================

def chunk_text(text, size=400, overlap=60):
    """Split policy text into overlapping chunks."""

    chunks = []
    start = 0

    while start < len(text):
        chunk = text[start:start + size].strip()

        if chunk:
            chunks.append(chunk)

        start += size - overlap

    return chunks


def load_policy_chunks():
    """Load policy documents and split them into chunks."""

    policy_folder = "data/policies"
    all_chunks = []

    for filename in sorted(os.listdir(policy_folder)):
        if filename.endswith(".txt"):
            file_path = os.path.join(policy_folder, filename)

            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            chunks = chunk_text(text)

            for index, chunk in enumerate(chunks):
                all_chunks.append({
                    "id": f"{filename}_{index}",
                    "source": filename,
                    "chunk": index,
                    "text": chunk
                })

    return all_chunks
def build_policy_collection(policy_chunks):
    """Create an in-memory ChromaDB collection for policy retrieval."""

    client = chromadb.Client()

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection = client.create_collection(
        name="tataplay_policies",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    collection.add(
        ids=[item["id"] for item in policy_chunks],
        documents=[item["text"] for item in policy_chunks],
        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in policy_chunks
        ]
    )

    return client, collection
def retrieve_policy(collection, query, k=3):
    """Retrieve the most relevant policy chunks."""

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for i in range(len(results["ids"][0])):
        distance = results["distances"][0][i]

        retrieved.append({
            "source": results["metadatas"][0][i]["source"],
            "similarity": round(1 - distance, 3),
            "text": results["documents"][0][i]
        })

    return retrieved

def evaluate_retrieval(collection, policy_chunks):
    """Evaluate ChromaDB retrieval against the expected policy files."""

    eval_df = pd.read_csv("data/raw/policy_eval.csv")

    # Combine chunks belonging to the same policy file
    policy_documents = {}

    for item in policy_chunks:
        source = item["source"]
        policy_documents.setdefault(source, "")
        policy_documents[source] += " " + item["text"]

    results = []
    answerable_count = 0
    top1_correct = 0
    top3_correct = 0
    keyword_correct = 0

    for _, row in eval_df.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]

        retrieved = retrieve_policy(collection, question, k=3)

        top1_source = retrieved[0]["source"]
        top1_similarity = retrieved[0]["similarity"]

        hit_at_3 = (
            expected_file in [item["source"] for item in retrieved]
            if pd.notna(expected_file) and expected_file != ""
            else False
        )

        # Keyword-search baseline
        query_words = set(re.findall(r"[a-z]+", question.lower()))
        query_words -= mock_llm.STOP

        keyword_scores = {}

        for source, document in policy_documents.items():
            document_words = set(re.findall(r"[a-z]+", document.lower()))
            keyword_scores[source] = len(query_words & document_words)

        keyword_source = sorted(
            keyword_scores,
            key=lambda source: (-keyword_scores[source], source)
        )[0]

        if pd.notna(expected_file) and expected_file != "":
            answerable_count += 1

            if top1_source == expected_file:
                top1_correct += 1

            if hit_at_3:
                top3_correct += 1

            if keyword_source == expected_file:
                keyword_correct += 1

        results.append({
            "question": question,
            "expected_file": expected_file,
            "top1_source": top1_source,
            "top1_similarity": top1_similarity,
            "hit_at_3": hit_at_3,
            "keyword_source": keyword_source
        })
    answerable_scores = [
        r["top1_similarity"] for r in results
        if pd.notna(r["expected_file"]) and r["expected_file"] != ""
    ]

    unanswerable_scores = [
        r["top1_similarity"] for r in results
        if pd.isna(r["expected_file"]) or r["expected_file"] == ""
    ]

    print("\nSIMILARITY SCORE ANALYSIS")
    print("Minimum answerable similarity:", min(answerable_scores))
    print("Maximum unanswerable similarity:", max(unanswerable_scores))
    print("\nRETRIEVAL EVALUATION")
    print("Total questions:", len(eval_df))
    print("Answerable questions:", answerable_count)
    print(
        "ChromaDB top-1 accuracy:",
        f"{top1_correct}/{answerable_count}"
    )
    print(
        "ChromaDB hit-at-3:",
        f"{top3_correct}/{answerable_count}"
    )
    print(
        "Keyword baseline top-1 accuracy:",
        f"{keyword_correct}/{answerable_count}"
    )

    return results

def answer_policy_question(collection, question, threshold=0.319):
    """Answer a question using retrieved policy context."""

    retrieved = retrieve_policy(collection, question, k=3)

    if not retrieved or retrieved[0]["similarity"] < threshold:
        return "I don't have enough information to answer that.", retrieved

    context = "\n\n".join(
        f'[{item["source"]}]\n{item["text"]}'
        for item in retrieved
    )

    system_message = (
        "POLICY ASSISTANT. Answer the question using only the policy "
        "context provided. Do not invent information. If the context "
        "does not contain the answer, say: "
        "I don't have enough information to answer that."
    )

    user_message = (
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{question}"
    )

    response = call_llm(
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message}
        ],
        temperature=0.0,
        max_tokens=300
    )

    return response, retrieved

def evaluate_rag_answers(collection):
    """Evaluate grounded and ungrounded policy answers."""

    eval_df = pd.read_csv("data/raw/policy_eval.csv")
    results = []

    for _, row in eval_df.iterrows():
        question = row["question"]

        # Grounded answer uses similarity threshold
        grounded_answer, retrieved = answer_policy_question(
            collection, question
        )

        # Ungrounded answer uses the LLM without policy context
        ungrounded_answer = call_llm(
            messages=[
                {
                    "role": "system",
                    "content": "POLICY ASSISTANT. Answer the question."
                },
                {
                    "role": "user",
                    "content": question
                }
            ],
            temperature=0.0,
            max_tokens=300
        )

        results.append({
            "question": question,
            "expected_file": row["expected_file"],
            "expected_fact": row["expected_fact"],
            "top1_source": retrieved[0]["source"] if retrieved else "",
            "top1_similarity": (
                retrieved[0]["similarity"] if retrieved else 0
            ),
            "hit_at_3": (
                row["expected_file"] in [
                    item["source"] for item in retrieved
                ]
                if pd.notna(row["expected_file"])
                and row["expected_file"] != ""
                else False
            ),
            "grounded_answer": grounded_answer,
            "ungrounded_answer": ungrounded_answer
        })

    output_df = pd.DataFrame(results)
    output_df.to_csv("outputs/rag_eval.csv", index=False)

    print("\nRAG ANSWER EVALUATION")
    print("Total questions:", len(output_df))
    print(
        "Grounded fallback answers:",
        sum(
            answer == "I don't have enough information to answer that."
            for answer in output_df["grounded_answer"]
        )
    )
    print("Saved: outputs/rag_eval.csv")

    return output_df

def evaluate_small_chunk_experiment():
    """Compare retrieval using 200-character chunks with 30 overlap."""

    small_chunks = []
    policy_folder = "data/policies"

    for filename in sorted(os.listdir(policy_folder)):
        if filename.endswith(".txt"):
            file_path = os.path.join(policy_folder, filename)

            with open(file_path, "r", encoding="utf-8") as file:
                text = file.read()

            chunks = chunk_text(text, size=200, overlap=30)

            for index, chunk in enumerate(chunks):
                small_chunks.append({
                    "id": f"{filename}_{index}",
                    "source": filename,
                    "chunk": index,
                    "text": chunk
                })

    # Create a separate ChromaDB collection
    client = chromadb.Client()

    embedding_function = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    collection = client.create_collection(
        name="tataplay_small_chunks",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedding_function
    )

    collection.add(
        ids=[item["id"] for item in small_chunks],
        documents=[item["text"] for item in small_chunks],
        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in small_chunks
        ]
    )

    eval_df = pd.read_csv("data/raw/policy_eval.csv")
    answerable = eval_df[eval_df["expected_file"].notna()]

    hit_at_3 = 0
    fact_found = 0
    grounded_fact_found = 0

    for _, row in answerable.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = str(row["expected_fact"]).lower()

        retrieved = retrieve_policy(collection, question, k=3)

        # Check whether the expected policy appears in top 3
        if expected_file in [item["source"] for item in retrieved]:
            hit_at_3 += 1

        # Check whether the expected fact appears in retrieved chunks
        retrieved_text = " ".join(
            item["text"] for item in retrieved
        ).lower()

        if expected_fact in retrieved_text:
            fact_found += 1

        # Check whether the grounded answer contains the expected fact
        grounded_answer, _ = answer_policy_question(
            collection, question
        )

        if expected_fact in grounded_answer.lower():
            grounded_fact_found += 1

    print("\nSMALL CHUNK EXPERIMENT")
    print("Chunk size: 200")
    print("Overlap: 30")
    print("Total chunks:", len(small_chunks))
    print("Answerable questions:", len(answerable))
    print("Hit-at-3:", f"{hit_at_3}/{len(answerable)}")
    print("Expected fact in retrieved chunks:",
          f"{fact_found}/{len(answerable)}")
    print("Expected fact in grounded answers:",
          f"{grounded_fact_found}/{len(answerable)}")


if __name__ == "__main__":

    # Reset the mock LLM before processing
    mock_llm.reset()

    # Load all support tickets
    tickets = pd.read_csv("data/raw/tickets.csv")

    results = []

    print("\nPROCESSING ALL TICKETS...")

    for _, row in tickets.iterrows():

        ticket_id = row["ticket_id"]
        ticket_text = str(row["text"])

        record, attempts, status = extract_ticket_with_retry(
            ticket_text
        )

        result_item = {
            "ticket_id": ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record.model_dump() if record is not None else None
        }

        results.append(result_item)

    # Save results as JSONL
    os.makedirs("outputs", exist_ok=True)

    with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as file:
        for item in results:
            file.write(json.dumps(item) + "\n")

    # Print summary
    valid_count = sum(
        1 for item in results if item["status"] == "valid"
    )

    manual_count = sum(
        1 for item in results if item["status"] == "manual_review"
    )

    print("\nTASK 3 EXTRACTION SUMMARY")
    print("Total tickets:", len(results))
    print("Valid tickets:", valid_count)
    print("Manual review:", manual_count)
    print("Saved: outputs/ticket_extractions.jsonl")
        # Task 4: Test policy chunking
    policy_chunks = load_policy_chunks()
        # Build ChromaDB policy collection
    client, collection = build_policy_collection(policy_chunks)

    print("\nCHROMADB COLLECTION")
    print("Total documents:", collection.count())

    # Test policy retrieval
    test_query = "What is the refund policy for a subscriber?"
    retrieved = retrieve_policy(collection, test_query, k=3)
    evaluation_results = evaluate_retrieval(collection, policy_chunks)
    rag_results = evaluate_rag_answers(collection)
    evaluate_small_chunk_experiment()

    print("\nPOLICY RETRIEVAL TEST")
    for item in retrieved:
        print("\nSource:", item["source"])
        print("Similarity:", item["similarity"])
        print("Text:", item["text"][:200])

    print("\nTASK 4 POLICY CHUNKING")
    print("Total policy chunks:", len(policy_chunks))

    for item in policy_chunks:
        print(item["source"], "->", item["chunk"])