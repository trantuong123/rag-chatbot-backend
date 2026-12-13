
import logging

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from app.models import QueryRequest, QueryResponse
from app.rag_pipeline import process_query
from app.config import settings


# ==============================
# LOGGING CONFIGURATION
# ==============================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==============================
# VALIDATE CONFIGURATION
# ==============================

settings.validate()


# ==============================
# FASTAPI APPLICATION
# ==============================

app = FastAPI(
    title="RAG Chatbot API - Quy chế Đào tạo",
    description=(
        "API tra cứu thông tin quy chế đào tạo "
        "sử dụng RAG với Gemini và Qdrant"
    ),
    version="1.1.0",
)


# ==============================
# CORS CONFIGURATION
# ==============================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://rag-chatbot-backend-fawn.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# HEALTH CHECK
# ==============================

@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "service": "rag-chatbot-backend"
    }


# ==============================
# CHAT ENDPOINT
# ==============================

@app.post("/chat", response_model=QueryResponse)
async def chat_endpoint(request: QueryRequest):

    question = request.question.strip()

    # Validate input
    if not question:
        raise HTTPException(
            status_code=400,
            detail="Câu hỏi không được để trống."
        )

    logger.info("Nhận câu hỏi mới: %s", question)

    try:
        # Run synchronous RAG processing in a worker thread
        result = await run_in_threadpool(
            process_query,
            question
        )

        # Validate result
        if not isinstance(result, dict):
            raise ValueError("Kết quả từ RAG Pipeline không hợp lệ.")

        if "answer" not in result:
            raise ValueError("RAG Pipeline không trả về answer.")

        if "sources" not in result:
            raise ValueError("RAG Pipeline không trả về sources.")

        response = QueryResponse(
            answer=result["answer"],
            sources=[
                {
                    "text": source["text"],
                    "score": source["score"],
                    "source": source["source"]
                }
                for source in result["sources"]
            ]
        )

        logger.info("Xử lý câu hỏi thành công.")

        return response

    except HTTPException:
        raise

    except Exception:
        # Print complete traceback in Render Logs
        logger.exception(
            "LỖI CHI TIẾT KHI XỬ LÝ CHAT"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Hệ thống đang gặp sự cố khi xử lý câu hỏi. "
                "Vui lòng thử lại sau."
            )
        )


# ==============================
# ROOT ENDPOINT
# ==============================

@app.get("/")
async def root():
    return {
        "message": "RAG Chatbot API đang hoạt động",
        "version": "1.1.0",
        "docs": "/docs",
        "health": "/health"
    }
