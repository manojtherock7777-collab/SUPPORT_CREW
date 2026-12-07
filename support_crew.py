import argparse
import os
from pathlib import Path
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool

from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

load_dotenv()

DEFAULT_INDEX_DIR = Path("./faiss_policy_index")
DEFAULT_POLICY_DIR = Path("./policies")


# ---------------------------------------------------------
# 1. Build or Load Persistent FAISS Index (.pdf + .txt)
# ---------------------------------------------------------
def get_policy_retriever(
    policy_dir: Path = DEFAULT_POLICY_DIR,
    index_dir: Path = DEFAULT_INDEX_DIR,
    rebuild: bool = False,
):
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    if index_dir.exists() and not rebuild:
        vectorstore = FAISS.load_local(
            str(index_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )
        return vectorstore.as_retriever(search_kwargs={"k": 4})

    documents = []
    if not policy_dir.exists():
        raise FileNotFoundError(f"Policy directory not found: {policy_dir}")

    for file_path in policy_dir.iterdir():
        if file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())
        elif file_path.suffix.lower() == ".txt":
            loader = TextLoader(str(file_path), encoding="utf-8")
            documents.extend(loader.load())

    if not documents:
        raise ValueError(f"No .pdf or .txt files found in {policy_dir}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(documents)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    index_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(index_dir))

    return vectorstore.as_retriever(search_kwargs={"k": 4})


# ---------------------------------------------------------
# 2. Define RAG Tool using @tool decorator (No classes)
# ---------------------------------------------------------
def create_policy_tool(retriever):
    @tool("Company Policy RAG Search")
    def search_company_policy(query: str) -> str:
        """
        Search company policy documents (both PDF and TXT files) to answer
        customer support questions about refunds, shipping, warranties, and rules.
        Pass a clear search query string as input.
        """
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant policy found in the company documents."

        results = []
        for doc in docs:
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page")
            location = f"{source} (page {page + 1})" if page is not None else source
            results.append(f"[{location}]\n{doc.page_content}")

        return "\n\n---\n\n".join(results)

    return search_company_policy


# ---------------------------------------------------------
# 3. Configure LLM (gpt-4o-mini), Agent, and Crew
# ---------------------------------------------------------
def build_support_crew(retriever) -> Crew:
    policy_tool = create_policy_tool(retriever)

    llm = LLM(
        model="openai/gpt-4o-mini",
        temperature=0.2,
    )

    support_agent = Agent(
        role="Customer Support Specialist",
        goal="Resolve customer queries accurately using only verified company policy documents and prior conversation context.",
        backstory=(
            "You are a helpful, polite customer support agent. You always check the "
            "company policy tool before answering any policy, refund, or shipping question, "
            "use the conversation history to resolve follow-ups, and never invent rules "
            "that are not in the retrieved documents."
        ),
        tools=[policy_tool],
        llm=llm,
        verbose=True,
    )

    support_task = Task(
        description=(
            "Previous conversation:\n{chat_history}\n\n"
            "Current customer query: '{customer_query}'\n\n"
            "Answer using the Company Policy RAG Search tool when policy facts are needed. "
            "Cite the source policy file in your answer. "
            "If the policy does not cover the question, state that clearly and offer to escalate."
        ),
        expected_output="A clear, polite, policy-backed customer support response.",
        agent=support_agent,
    )

    return Crew(
        agents=[support_agent],
        tasks=[support_task],
        verbose=True,
    )


# ---------------------------------------------------------
# 4. Multi-Turn Chat Loop & CLI Arguments
# ---------------------------------------------------------
def format_history(history: list[tuple[str, str]], max_turns: int = 6) -> str:
    if not history:
        return "None"
    recent = history[-max_turns:]
    return "\n".join(f"Customer: {u}\nAgent: {a}" for u, a in recent)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the CrewAI Customer Support Agent with a persistent FAISS policy index."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force rebuilding the FAISS index from ./policies before starting chat.",
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=DEFAULT_POLICY_DIR,
        help="Directory containing .pdf and .txt policy files (default: ./policies).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIR,
        help="Directory to store/load the FAISS index (default: ./faiss_policy_index).",
    )
    return parser.parse_args()


def run_chat(crew: Crew):
    chat_history: list[tuple[str, str]] = []
    print("Customer Support Assistant ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        user_query = input("Customer: ").strip()
        if not user_query:
            continue
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        result = crew.kickoff(
            inputs={
                "customer_query": user_query,
                "chat_history": format_history(chat_history),
            }
        )
        answer = str(result)
        chat_history.append((user_query, answer))
        print(f"\nAgent: {answer}\n" + "-" * 50)


if __name__ == "__main__":
    args = parse_args()
    retriever = get_policy_retriever(
        policy_dir=args.policy_dir,
        index_dir=args.index_dir,
        rebuild=args.rebuild,
    )
    support_crew = build_support_crew(retriever)
    run_chat(support_crew)