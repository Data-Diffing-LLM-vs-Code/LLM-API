# Snippets for Testing
The "generate report" endpoint expects two xml files and a json object which defines the used components in the comparison. Here is an example of such a json object (the shown values here are the default values meaning sending an empty object would have the same effect): 
```json
{
  "model": "qwen3.5:9b-base",
  "chunker": "AdaptiveChunker",
  "chunker_options": {
    "max_chars": 2500,
    "chunk_overlap": 1000
  },
  "encoder": "JinaCodeEncoder",
  "retriever": "HierarchicalRetriever",
  "reranker": "BgeReranker",
  "topology": "OrchestratorWorkerTopology",
  "topology_options": {
    "max_concurrency": 2,
    "max_rounds": 2,
    "critic_tool_calls": 1
  },
  "behavior": "PEVBehavior",
  "behavior_options": {
    "max_retries": 2,
    "max_tool_calls": 1,
    "max_steps": 4,
    "tool_top_n": 3,
    "top_n": 3
  }
}
```
Also note that some the chunker-, topology- and behavior options can be omitted depending on the used chunker, topology and behavior. For example, the PVEBehavior only requires the max_retries and max_tool_calls params. Yet, you can still set parameters that only required other behavior patterns (though they wont be used and accessed). The same applies to the chunker and topology options.

## Valid Values per Component:
```
model: ["qwen3.5:9b-base"]
chunker: ["AdaptiveChunker", "StructuralChunker"]
chunker_options: is explained later on
encoder: ["BgeM3Encoder", "JinaCodeEncoder", "Qwen3Encoder"]
retriever: ["HierarchicalRetriever", "VectorRetriever"]
reranker: ["BgeReranker", "JinaReranker", "QwenReranker"]
topology: ["OrchestratorWorkerTopology", "SingleAgentTopology", "GeneratorCriticTopology"]
topology_options: is explained later on
behavior: ["PEVBehavior", "SinglePassBehavior", "ReActBehavior"]
behavior_options: is explained later on
```
## Chunker Options
The chunker options are sent as an extra json object in the report options. It can feature two parameters: max_chars (default=2500) and chunk_overlap (default=1000). Both of these parameters are accessed when using the AdaptiveChunker. 

## Topology Options
The topology options are also sent as an extra json object in the report options. It can feature three parameters: max_concurrency (default=2), max_rounds (default=2) and critic_tool_calls (default=1). The max_concurrency parameter is important when the OrchestratorWorkerTopology is used. The max_rounds and critic_tool_calls parameters are used when opting for the GeneratorCriticTopology. The SingleAgentTopology does not require any of these parameters.

## Behavior Options
The behavior options can feature five parameters: max_retries (default=2), max_tool_calls (default=1), max_steps (default=4), tool_top_n (default=3) and top_n (default=3). The max_retries and max_tool_calls parameters are required when using the PEVBehavior. The max_steps and tool_top_n parameters are used when the ReActBehavior is used. The SinglePassBehavior requires the top_n variable.