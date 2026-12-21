import os
import pandas as pd
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
from groq import Groq
from langchain_community.retrievers import TFIDFRetriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq

load_dotenv()

engine = create_engine(os.getenv('DATABASE_URL'))
groq_client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# ── Embeddings (local, free, no API needed) ───────────────────────
class DirectFastEmbed(Embeddings):
    """Calls fastembed directly. langchain's FastEmbedEmbeddings wrongly rejects
    fastembed 0.10+ (string compare: '0.10.0' < '0.2.0')."""
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts):
        return [v.tolist() for v in self.model.embed(list(texts))]

    def embed_query(self, text):
        return next(iter(self.model.query_embed(text))).tolist()

def get_embeddings():
    return DirectFastEmbed()

# ── Step 1: Load data ─────────────────────────────────────────────
def load_data():
    sales = pd.read_sql("SELECT * FROM sales_performance", engine)
    reps  = pd.read_sql("SELECT * FROM reps", engine)
    mkt   = pd.read_sql("SELECT * FROM market_share", engine)
    return sales, reps, mkt

# ── Step 2: Create documents ──────────────────────────────────────
def create_documents(sales, reps, mkt):
    docs = []

    rep_summary = (sales.groupby('rep_id')
                   .agg(avg_attainment=('attainment_pct', 'mean'),
                        total_sales=('actual_sales', 'sum'),
                        total_visits=('total_visits', 'sum'))
                   .reset_index())
    rep_summary = rep_summary.merge(
        reps[['rep_id','name','region','territory','drug_promoted']],
        on='rep_id')

    for _, row in rep_summary.iterrows():
        status = "above quota" if row['avg_attainment'] >= 100 else "below quota"
        docs.append(Document(page_content=f"""
        Sales Rep: {row['name']} (ID: {row['rep_id']})
        Region: {row['region']}, Territory: {row['territory']}
        Drug Promoted: {row['drug_promoted']}
        Average Attainment: {row['avg_attainment']:.1f}% ({status})
        Total Sales: Rs {row['total_sales']:,.0f}
        Total Doctor Visits: {row['total_visits']}
        """))

    region_summary = (sales.groupby('region')
                      .agg(total_sales=('actual_sales', 'sum'),
                           avg_attainment=('attainment_pct', 'mean'))
                      .reset_index())

    for _, row in region_summary.iterrows():
        docs.append(Document(page_content=f"""
        Region: {row['region']}
        Total Sales: Rs {row['total_sales']:,.0f}
        Average Attainment: {row['avg_attainment']:.1f}%
        """))

    drug_summary = (sales.groupby('drug')
                    .agg(total_sales=('actual_sales', 'sum'),
                         avg_attainment=('attainment_pct', 'mean'))
                    .reset_index())

    for _, row in drug_summary.iterrows():
        docs.append(Document(page_content=f"""
        Drug: {row['drug']}
        Total Sales: Rs {row['total_sales']:,.0f}
        Average Attainment: {row['avg_attainment']:.1f}%
        """))

    mkt_summary = (mkt.groupby(['drug','region'])
                   .agg(avg_market_share=('market_share_pct', 'mean'),
                        avg_prescriptions=('total_prescriptions', 'mean'))
                   .reset_index())

    for _, row in mkt_summary.iterrows():
        docs.append(Document(page_content=f"""
        Drug: {row['drug']} in {row['region']} region
        Average Market Share: {row['avg_market_share']:.1f}%
        Average Monthly Prescriptions: {row['avg_prescriptions']:.0f}
        """))

    return docs

# ── Step 3: Build FAISS vectorstore ──────────────────────────────
def build_vectorstore(docs):
    print("Building embeddings...")
    embeddings = get_embeddings()
    from langchain_community.vectorstores import FAISS
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local("data/faiss_index")
    print(f"Vector store built with {len(docs)} documents")
    return vectorstore

def load_vectorstore():
    embeddings = get_embeddings()
    from langchain_community.vectorstores import FAISS
    return FAISS.load_local(
        "data/faiss_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

# ── Step 4: RAG Chain using Groq ─────────────────────────────────
def build_retriever(docs, k=5):
    """Try embeddings (FAISS + fastembed, in memory). If that fails, fall back to TF-IDF."""
    global RETRIEVER_INFO
    try:
        from langchain_community.vectorstores import FAISS
        vs = FAISS.from_documents(docs, get_embeddings())
        RETRIEVER_INFO = "embeddings (FAISS + fastembed)"
        return vs.as_retriever(search_kwargs={"k": k})
    except Exception as e:
        RETRIEVER_INFO = f"TF-IDF fallback, embeddings failed: {type(e).__name__}: {e}"
        print(RETRIEVER_INFO)
        return TFIDFRetriever.from_documents(docs, k=k)

RETRIEVER_INFO = ""

def build_rag_chain(vectorstore=None, retriever=None):
    llm = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=os.getenv('GROQ_API_KEY'),
        temperature=0.1
    )

    if retriever is None:
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

    prompt = PromptTemplate.from_template("""
    You are a pharma sales analytics assistant for PharmaIQ.
    Answer questions about sales rep performance, regional analytics,
    drug performance and market share using ONLY the provided context.
    Always mention specific numbers and names when available.
    If the answer is not in the context, say "I don't have enough data."

    Context: {context}
    Question: {question}
    Answer:""")

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# ── Step 5: NL-to-SQL using Groq ─────────────────────────────────
def nl_to_sql(question: str) -> str:
    schema = """
    Tables and their EXACT column names:

    reps(rep_id, name, email, region, territory, drug_promoted, hire_date, manager)

    sales_performance(id, rep_id, month, quota, actual_sales, attainment_pct, 
                  drug, region, territory, new_doctors_reached, total_visits)
    NOTE: in sales_performance, the drug column is called 'drug' NOT 'drug_promoted'

    market_share(id, month, region, drug, market_share_pct, 
             total_prescriptions, competitor_share_pct)

    doctor_visits(id, rep_id, doctor_id, doctor_name, specialty, 
              visit_date, drug_detailed, follow_up, prescription_generated)

    IMPORTANT RULES:
    - Use 'drug' column from sales_performance for drug-related queries on sales
    - Use 'drug_promoted' from reps only for rep profile queries
    - Always use exact column names as listed above
    """

    prompt = f"""You are a SQL expert. Convert this question to a PostgreSQL query.

{schema}

Rules:
- Return ONLY the SQL query, nothing else
- No markdown, no backticks, no explanation
- Use proper PostgreSQL syntax
- Always LIMIT to 20 rows unless asked for all

Question: {question}
SQL:"""

    response = groq_client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}]
    )
    sql = response.choices[0].message.content.strip()
    sql = sql.replace('```sql', '').replace('```', '').strip()
    return sql

def run_sql(sql: str) -> pd.DataFrame:
    try:
        with engine.connect() as conn:
            result = pd.read_sql(text(sql), conn)
        return result
    except Exception as e:
        return pd.DataFrame({'Error': [str(e)]})

# ── Main ──────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("Loading data from Supabase...")
    sales, reps, mkt = load_data()

    print("Creating documents...")
    docs = create_documents(sales, reps, mkt)

    if not os.path.exists("data/faiss_index"):
        print("Building vector store...")
        vectorstore = build_vectorstore(docs)
    else:
        print("Loading existing vector store...")
        vectorstore = load_vectorstore()

    print("Building RAG chain...")
    chain = build_rag_chain(vectorstore)

    print("\n" + "="*50)
    print("PharmaIQ Sales Intelligence Assistant")
    print("="*50)
    print("Commands: 'rag' for AI answer, 'sql' for data query, 'quit' to exit")
    print("="*50 + "\n")

    while True:
        mode = input("Mode (rag/sql): ").strip().lower()

        if mode == 'quit':
            print("Goodbye!")
            break

        question = input("Your question: ").strip()

        if mode == 'rag':
            print("\nThinking...")
            answer = chain.invoke(question)
            print(f"\nAnswer: {answer}\n")

        elif mode == 'sql':
            print("\nGenerating SQL...")
            sql = nl_to_sql(question)
            print(f"SQL: {sql}")
            result = run_sql(sql)
            print(f"\nResult:")
            print(result.to_string())
            print()

        else:
            print("Invalid mode. Type 'rag', 'sql', or 'quit'\n")

def get_retriever_info():
    return RETRIEVER_INFO