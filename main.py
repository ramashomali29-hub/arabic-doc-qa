import logging
import os
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from llm import LLMConfigError
from agent import ask_agent
from rag import add_pdf, ask
import tempfile
from convert import pdf_to_word

logger = logging.getLogger(__name__)

app = FastAPI(title="Arabic Document Q&A")
os.makedirs("uploads", exist_ok=True)
STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
MAX_SIZE = 10 * 1024 * 1024  # 10 MB


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/", include_in_schema=False)
def home():
    # the page may load only its own files: no inline or third-party scripts
    return FileResponse(os.path.join(STATIC, "index.html"), headers={
        "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        "X-Content-Type-Options": "nosniff",
    })


@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if not data.startswith(b"%PDF") or len(data) > MAX_SIZE:
        raise HTTPException(400, "Only PDF files under 10 MB are allowed")
    safe_name = os.path.basename(file.filename)
    path = os.path.join("uploads", safe_name)
    with open(path, "wb") as f:
        f.write(data)
    return {"file": safe_name, "chunks": add_pdf(path)}


class Citation(BaseModel):
    file: str
    page: int
    article: int | None = None
    score: float
    ocr: bool = False


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[Citation]
    sources: list[str]


@app.post("/ask", response_model=AskResponse)
def ask_question(q: Question):
    result = ask(q.question)
    # "sources" keeps the original human-readable format for existing clients
    result["sources"] = [f"{c['file']} - page {c['page']}" for c in result["citations"]]
    return result


class AgentCitation(BaseModel):
    number: int
    kind: str  # passage, article or calculator
    file: str | None = None
    page: int | None = None
    article: int | None = None
    score: float | None = None
    text: str | None = None  # the source itself, so the reader can check the answer


class AgentStep(BaseModel):
    tool: str
    args: dict


class AgentResponse(BaseModel):
    answer: str
    grounded: bool
    citations: list[AgentCitation]
    steps: list[AgentStep]


@app.post("/agent/ask", response_model=AgentResponse)
def ask_the_agent(q: Question):
    try:
        return ask_agent(q.question)
    except LLMConfigError as e:
        raise HTTPException(500, str(e))
    except Exception as e:  # model offline, quota, network: do not leak details to the client
        logger.error("Agent failed: %s", type(e).__name__)
        raise HTTPException(503, "The language model is not available. Try again in a minute.")


@app.post("/convert")
async def convert_pdf_to_word(file: UploadFile = File(...)):
    # read the uploaded file
    data = await file.read()

    if len(data) > MAX_SIZE:
        return {"error": "File too large (max 10 MB)."}

    # basic validation: must be a real PDF
    if not data.startswith(b"%PDF"):
        return {"error": "The uploaded file is not a valid PDF."}

    # save the PDF to a temp file
    tmp_dir = tempfile.mkdtemp()
    pdf_path = os.path.join(tmp_dir, "input.pdf")
    with open(pdf_path, "wb") as f:
        f.write(data)

    # convert
    docx_path = os.path.join(tmp_dir, "output.docx")
    broken = pdf_to_word(pdf_path, docx_path)

    # the downloaded file keeps the original name but with .docx
    out_name = os.path.splitext(file.filename)[0] + ".docx"

    headers = {}
    if broken:
        headers["X-Warning"] = "Arabic text may be broken; this PDF likely needs OCR."

    return FileResponse(
        docx_path,
        filename=out_name,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers=headers,
    )