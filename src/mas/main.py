import logging
from pathlib import Path
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from mas import (
    CRITIC_SYSTEM_PROMPT,
    DIFF_SYSTEM_PROMPT,
    REACT_SYSTEM_PROMPT,
    TOOL_RETRIEVAL_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    GeneratorCriticTopology,
    OrchestratorWorkerTopology,
    PEVBehavior,
    ReActBehavior,
    SingleAgentTopology,
    SinglePassBehavior,
    XmlDiffHarness,
)
from rag import (
    AdaptiveChunker,
    BgeM3Encoder,
    BgeReranker,
    HierarchicalRetriever,
    XMLRagPipeline,
    get_qdrant_client, StructuralChunker, JinaCodeEncoder, Qwen3Encoder, VectorRetriever, QwenReranker, JinaReranker,
)


def main(file_a_xml, file_b_xml, uid, options) -> None:
    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    project_root = Path(__file__).resolve().parent.parent.parent
    #file_a_xml = (project_root / "data" / "file_a.xml").read_text(encoding="utf-8")
    #file_b_xml = (project_root / "data" / "file_b.xml").read_text(encoding="utf-8")

    if options["chunker"]=="AdaptiveChunker":
        chunker = AdaptiveChunker(max_chars=25000, chunk_overlap=1000)
    else:
        chunker = StructuralChunker()

    if options["encoder"]=="BgeM3Encoder":
        encoder = BgeM3Encoder()
    elif options["encoder"]=="JinaCodeEncoder":
        encoder = JinaCodeEncoder()
    else:
        encoder = Qwen3Encoder()

    if options["retriever"]=="HierarchicalRetriever":
        retriever = HierarchicalRetriever()
    else:
        retriever = VectorRetriever()

    if options["reranker"]=="BgeReranker":
        reranker = BgeReranker()
    elif options["reranker"]=="JinaReranker":
        reranker = JinaReranker()
    else:
        reranker = QwenReranker()

    pipeline = XMLRagPipeline(
        qdrant_client=get_qdrant_client(),
        collection_name="xml_diff",
        chunker=chunker,
        encoder=encoder,
        retriever=retriever,
        reranker=reranker,
    )

    llm = ChatOllama(
        model="qwen3.5:9b",
        temperature=0.15,
        top_p=0.95,
        top_k=64,
        reasoning=False,
        num_ctx=50000,
        num_predict=20000,
        repeat_penalty=1.15,
        repeat_last_n=256,
    )

    with pipeline:
        chunks_b = pipeline.chunk(file_b_xml, doc_id="file_b")
        indexed_count = pipeline.index_chunks(chunks_b, recreate=True)
        logging.info("Indexed %d chunks from File B into '%s'.", indexed_count, pipeline.collection_name)

        if options["topology"]=="OrchestratorWorkerTopology":
            topology = OrchestratorWorkerTopology(
                max_concurrency=2,
                verifier_prompt=VERIFIER_SYSTEM_PROMPT,
            )
        elif options["topology"]=="GeneratorCriticTopology":
            topology = GeneratorCriticTopology(
                max_rounds=2,
                critic_tool_calls=1,
                critic_prompt=CRITIC_SYSTEM_PROMPT,
                tool_retrieval_prompt=TOOL_RETRIEVAL_PROMPT
            )
        else:
            topology = SingleAgentTopology(scratchpad_path="scratchpad.json")

        if options["behavior"]=="PEVBehavior":
            behavior = PEVBehavior(
                max_retries=2,
                max_tool_calls=1,
                tool_retrieval_prompt=TOOL_RETRIEVAL_PROMPT,
            )
        elif options["behavior"]=="ReActBehavior":
            behavior = ReActBehavior(
                max_steps=4,
                tool_top_n=3,
                react_prompt=REACT_SYSTEM_PROMPT
            )
        else:
            behavior = SinglePassBehavior(top_n=3)

        harness = XmlDiffHarness(
            pipeline=pipeline,
            llm=llm,
            diff_prompt=DIFF_SYSTEM_PROMPT,
            topology=topology,
            behavior=behavior,
            doc_id="file_b",
        )
        diff_json = harness.run(source_xml=file_a_xml, target_xml=file_b_xml)

        output_path = project_root / "reports" / f"{uid}" / "changes.json"
        output_path.write_text(diff_json, encoding="utf-8")
        logging.info("Saved diff output to %s", output_path)
        #print(diff_json)


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    file_a = project_root / "data" / "file_a.xml"
    file_b = project_root / "data" / "file_b.xml"

    main(file_a.read_text(encoding="utf-8"), file_b.read_text(encoding="utf-8"))
