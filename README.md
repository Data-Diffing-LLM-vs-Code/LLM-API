# Snippets for Testing
The "generate report" endpoint expects two xml files and a json object which defines the used components in the comparison. Now follows an example of such a json object (the used components here are the default values meaning sending an empty array would have the same effect): 
```json
{
  "model": "qwen3.5:9b-base",
  "chunker": "AdaptiveChunker",
  "encoder": "BgeM3Encoder",
  "retriever": "HierarchicalRetriever",
  "reranker": "BgeReranker",
  "topology": "OrchestratorWorkerTopology",
  "behavior": "PEVBehavior"
}
```
Valid values per component:
```
model: ["qwen3.5:9b-base"]
chunker: ["AdaptiveChunker", "StructuralChunker"]
encoder: ["BgeM3Encoder", "JinaCodeEncoder", "Qwen3Encoder"]
retriever: ["HierarchicalRetriever", "VectorRetriever"]
reranker: ["BgeReranker", "JinaReranker", "QwenReranker"]
topology: ["OrchestratorWorkerTopology", "SingleAgentTopology", "GeneratorCriticTopology"]
behavior: ["PEVBehavior", "SinglePassBehavior", "ReActBehavior"]
```