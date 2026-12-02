"""expose Fetchdex semantic search and RAG search through HTTP"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from source.rag import rag_search
from source.semantic import index_documents, semantic_search


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """synchronize the documents folder once when the API starts"""
    index_documents()
    print("----------------------------------------")
    print("DOCUMENT INDEXING COMPLETE.")
    print("FETCHDEX APPLICATION STARTUP COMPLETE.")
    print("----------------------------------------")
    try:
        yield
    # everything below runs on shutdown
    finally:
        print("----------------------------------------")
        print("FETCHDEX APPLICATION SHUTDOWN COMPLETE.")
        print("----------------------------------------")


app = FastAPI(title="Fetchdex",description="Semantic search and RAG API.",version="2.0.0",lifespan=lifespan,)

class AskRequest(BaseModel):
    """validate the JSON body sent to the ask endpoint"""
    question: str = Field(..., min_length=1, max_length=1000)

# semantic search endpoint
@app.get("/search")
def search(query: str = Query(..., min_length=1, max_length=1000), chunks: int = Query(3, ge=1, le=10),):
    """return semantic matches without calling the LLM"""
    try:
        results = semantic_search(query, chunks)
        return {
            "query": query,
            "results": [
                {
                    "text": result["text"],
                    "source": result["metadata"]["source"],
                }
                for result in results
            ],
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Search failed: {error}") from error


@app.post("/ask")
def ask(request: AskRequest):
    """let the model answer directly or use retrieved document evidence"""
    if not request.question.strip(): raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        response = rag_search(request.question)
        return {
            "query": request.question,
            "answer": response["answer"],
            "answer_source": response["answer_source"],
            "retrieved_sources": response["retrieved_sources"],
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"RAG answer failed: {error}") from error


@app.get("/health")
def health():
    """return a simple liveness response"""
    return {"status": "ok"}
