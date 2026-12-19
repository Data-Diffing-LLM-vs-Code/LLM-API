import logging
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal
from fastapi import File, Form, UploadFile, FastAPI, HTTPException
import uuid
from mas import main as mas
from fastapi import BackgroundTasks

app = FastAPI()

is_generating = False
currently_generating_report = ""
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

class ChunkerOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_chars: int = Field(default=2500, ge=0)
    chunk_overlap: int = Field(default=1000, ge=0)

class TopologyOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_concurrency: int = Field(default=2, ge=0)
    max_rounds: int = Field(default=2, ge=0)
    critic_tool_calls: int = Field(default=1, ge=0)

class BehaviorOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_retries: int = Field(default=2, ge=0)
    max_tool_calls: int = Field(default=1, ge=0)
    max_steps: int = Field(default=4, ge=0)
    tool_top_n: int = Field(default=3, ge=0)
    top_n: int = Field(default=3, ge=0)

class ReportOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Literal["qwen3.5:9b-base"] = "qwen3.5:9b-base"
    chunker: Literal["AdaptiveChunker", "StructuralChunker"] = "AdaptiveChunker"
    chunker_options: ChunkerOptions = Field(default_factory=ChunkerOptions)
    encoder: Literal["BgeM3Encoder", "JinaCodeEncoder", "Qwen3Encoder"] = "BgeM3Encoder"
    retriever: Literal["HierarchicalRetriever", "VectorRetriever"] = "HierarchicalRetriever"
    reranker: Literal["BgeReranker", "JinaReranker", "QwenReranker"] = "BgeReranker"
    topology: Literal[
        "OrchestratorWorkerTopology", "SingleAgentTopology", "GeneratorCriticTopology"] = "OrchestratorWorkerTopology"
    topology_options: TopologyOptions = Field(default_factory=TopologyOptions)
    behavior: Literal["PEVBehavior", "SinglePassBehavior", "ReActBehavior"] = "PEVBehavior"
    behavior_options: BehaviorOptions = Field(default_factory=BehaviorOptions)


def run_report(file_a, file_b, uid, options):
    global is_generating
    global currently_generating_report
    try:
        mas.main(file_a, file_b, uid, options)
    finally:
        is_generating = False
        currently_generating_report = ""


@app.get("/")
def read_root():
    return {"message": "Servas, world!"}

@app.get("/status")
def get_status():
    global is_generating
    global currently_generating_report
    if is_generating:
        return {"status": "generating", "uid": currently_generating_report}
    else:
        return {"status": "idle", "uid": None}

@app.post("/reports")
async def generate_report(
        background_tasks: BackgroundTasks,
        file_a: UploadFile = File(...),
        file_b: UploadFile = File(...),
        options: str = Form("{}"),
):
    global is_generating
    global currently_generating_report
    project_root = Path(__file__).resolve().parent.parent.parent

    if is_generating:
        raise HTTPException(status_code=400, detail="Report generation is already in progress. Please wait.")

    file_a_content = (await file_a.read()).decode("utf-8")
    file_b_content = (await file_b.read()).decode("utf-8")
    try:
        options_dict = ReportOptions.model_validate_json(options).model_dump()
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=f"Invalid options: {e.errors()}")

    logging.info(f"Received options {options_dict}")

    if not file_a_content:
        raise HTTPException(status_code=400, detail="file_a is empty")

    if not file_b_content:
        raise HTTPException(status_code=400, detail="file_b is empty")

    uid = str(uuid.uuid4())

    report_dir = Path(project_root / "reports" / f"{uid}")
    report_dir.mkdir()
    Path(report_dir / "file_a.xml").write_text(file_a_content, encoding="utf-8")
    Path(report_dir / "file_b.xml").write_text(file_b_content, encoding="utf-8")

    is_generating = True
    currently_generating_report = uid
    background_tasks.add_task(run_report, file_a_content, file_b_content, uid, options_dict)

    return {"message": "Report generation started", "uid": uid}


@app.get("/reports/{uid}")
def retrieve_report(uid):
    archive = BytesIO()
    project_root = Path(__file__).resolve().parent.parent.parent

    file_a = Path(project_root / "reports" / uid / "file_a.xml")
    file_b = Path(project_root / "reports" / uid / "file_b.xml")
    report = Path(project_root / "reports" / uid / "changes.json")

    if not file_a.exists() or not file_b.exists() or not report.exists():
        raise HTTPException(status_code=404, detail="Report not found")

    file_a_content = file_a.read_text(encoding="utf-8")
    file_b_content = file_b.read_text(encoding="utf-8")
    report_content = report.read_text(encoding="utf-8")

    with ZipFile(archive, "w", ZIP_DEFLATED) as zip_file:
        zip_file.writestr("file_a.xml", file_a_content)
        zip_file.writestr("file_b.xml", file_b_content)
        zip_file.writestr("report.json", report_content)

    archive.seek(0)

    return StreamingResponse(
        archive,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{uid}.zip"'},
    )
