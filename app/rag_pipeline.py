
import logging
import time
import errno

from google import genai
from google.genai import types
from qdrant_client import QdrantClient

from app.config import settings


# ==========================================
# LOGGING
# ==========================================

logger = logging.getLogger(__name__)


# ==========================================
# INITIALIZE CLIENTS
# ==========================================

genai_client = genai.Client(
    api_key=settings.GEMINI_API_KEY
)

qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
    timeout=30
)


# ==========================================
# RETRY HELPER
# ==========================================

def is_transient_error(error: Exception) -> bool:
    """Kiểm tra lỗi có khả năng phục hồi khi thử lại."""

    message = str(error).lower()

    # Lỗi kết nối mạng
    network_errors = [
        "connection reset",
        "connection refused",
        "connection aborted",
        "connection error",
        "timed out",
        "timeout",
        "temporarily unavailable",
        "remote disconnected",
        "server disconnected",
        "broken pipe"
    ]

    if any(item in message for item in network_errors):
        return True

    # Lỗi HTTP có thể thử lại
    retry_statuses = [
        "429", "500", "502", "503", "504",
        "resource_exhausted",
        "service_unavailable",
        "unavailable"
    ]

    if any(item in message for item in retry_statuses):
        return True

    # Kiểm tra mã lỗi hệ điều hành
    if isinstance(error, OSError):
        return error.errno in [
            errno.ECONNRESET,
            errno.ECONNABORTED,
            errno.ETIMEDOUT,
            errno.EPIPE
        ]

    return False


def retry_operation(operation, operation_name: str, max_attempts=3):
    """Thử lại thao tác khi gặp lỗi kết nối tạm thời."""

    last_error = None

    for attempt in range(max_attempts):
        try:
            return operation()

        except Exception as error:
            last_error = error

            if not is_transient_error(error):
                logger.exception(
                    "%s thất bại do lỗi không thể retry",
                    operation_name
                )
                raise

            if attempt == max_attempts - 1:
                logger.exception(
                    "%s thất bại sau %s lần thử",
                    operation_name,
                    max_attempts
                )
                raise

            wait_time = 2 ** attempt

            logger.warning(
                "%s gặp lỗi kết nối. Thử lại lần %s sau %s giây: %s",
                operation_name,
                attempt + 2,
                wait_time,
                error
            )

            time.sleep(wait_time)

    raise last_error


# ==========================================
# 1. GENERATE EMBEDDING
# ==========================================

def get_embedding(
    text: str,
    task_type: str = "RETRIEVAL_DOCUMENT"
) -> list[float]:

    if not text or not text.strip():
        raise ValueError("Nội dung tạo embedding không được để trống.")

    def request_embedding():
        result = genai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=768
            )
        )

        if not result.embeddings:
            raise ValueError("Gemini không trả về embedding.")

        values = result.embeddings[0].values

        if not values or len(values) != 768:
            raise ValueError(
                "Embedding không hợp lệ hoặc không đủ 768 chiều."
            )

        return values

    return retry_operation(
        request_embedding,
        "Gemini Embedding",
        max_attempts=3
    )


# ==========================================
# 2. SEARCH QDRANT
# ==========================================

def search_vector_db(
    query_embedding: list[float],
    top_k: int = 5
) -> list[dict]:

    if not query_embedding or len(query_embedding) != 768:
        raise ValueError("Vector truy vấn không hợp lệ.")

    def request_search():
        return qdrant_client.search(
            collection_name=settings.COLLECTION_NAME,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True
        )

    search_result = retry_operation(
        request_search,
        "Qdrant Vector Search",
        max_attempts=3
    )

    results = []

    for hit in search_result:
        payload = hit.payload or {}

        results.append({
            "text": payload.get("text", ""),
            "score": float(hit.score),
            "source": payload.get("source", "")
        })

    logger.info(
        "Qdrant tìm thấy %s tài liệu liên quan.",
        len(results)
    )

    return results


# ==========================================
# 3. GENERATE ANSWER WITH GEMINI
# ==========================================

def generate_answer(
    query: str,
    context_chunks: list[dict]
) -> str:

    if not context_chunks:
        return (
            "Tôi không tìm thấy thông tin liên quan "
            "trong tài liệu quy chế."
        )

    context_parts = []

    for index, chunk in enumerate(context_chunks):
        source = chunk.get("source", "")

        source_info = (
            f"[Nguồn: {source}]"
            if source else ""
        )

        context_parts.append(
            f"--- Đoạn {index + 1} {source_info} ---\n"
            f"{chunk.get('text', '')}"
        )

    context = "\n\n".join(context_parts)

    prompt = f"""
Bạn là một trợ lý ảo chuyên về quy chế đào tạo
của trường đại học.

NHIỆM VỤ:
Trả lời câu hỏi của người dùng chính xác,
chỉ dựa trên thông tin trong NGỮ CẢNH.

QUY TẮC:
1. Không tự bịa thông tin.
2. Nếu không có thông tin, trả lời:
"Tôi không tìm thấy thông tin này trong tài liệu quy chế."
3. Luôn trích dẫn nguồn, tên tài liệu,
số điều và khoản nếu có.
4. Trả lời bằng tiếng Việt.
5. Trình bày ngắn gọn, rõ ràng, dễ hiểu.

NGỮ CẢNH:
{context}

CÂU HỎI:
{query}

TRẢ LỜI:
"""

    # Giữ nguyên danh sách model dự phòng hiện tại.
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash"
    ]

    last_error = None

    for model_name in models_to_try:

        logger.info("Đang thử Gemini model: %s", model_name)

        try:

            def request_answer():
                response = genai_client.models.generate_content(
                    model=model_name,
                    contents=prompt
                )

                if not response.text:
                    raise ValueError(
                        f"Model {model_name} trả về nội dung rỗng."
                    )

                return response.text

            answer = retry_operation(
                request_answer,
                f"Gemini Generation ({model_name})",
                max_attempts=3
            )

            logger.info(
                "Sinh câu trả lời thành công bằng %s",
                model_name
            )

            return answer

        except Exception as error:

            last_error = error

            logger.exception(
                "Gemini model %s thất bại.",
                model_name
            )

            # Chuyển model tiếp theo nếu model hiện tại thất bại.
            continue

    raise RuntimeError(
        "Không thể sinh câu trả lời bằng các Gemini model dự phòng."
    ) from last_error


# ==========================================
# 4. COMPLETE RAG PIPELINE
# ==========================================

def process_query(query: str) -> dict:

    if not query or not query.strip():
        raise ValueError("Câu hỏi không được để trống.")

    query = query.strip()

    logger.info("Bắt đầu xử lý RAG query.")

    # Step 1: Embedding
    query_embedding = get_embedding(
        query,
        task_type="RETRIEVAL_QUERY"
    )

    # Step 2: Vector Search
    search_results = search_vector_db(
        query_embedding,
        top_k=5
    )

    if not search_results:
        return {
            "answer": (
                "Tôi không tìm thấy thông tin liên quan "
                "trong tài liệu quy chế."
            ),
            "sources": []
        }

    # Step 3: Generate Answer
    answer = generate_answer(
        query,
        search_results
    )

    # Step 4: Return result
    logger.info("RAG Pipeline xử lý thành công.")

    return {
        "answer": answer,
        "sources": search_results
    }
