"""Detector modules for text-based prompt injection detection.

Each detector implements a `detect(file_path: str) -> List[int]` interface
that processes a JSONL file and returns IDs of samples classified as injections.

Available detectors:
- kad: Known-Answer Detection using Mistral-7B canary prompts
- promptarmor: Zero-shot GPT-4o classification
- embedding_t: Sentence embedding + LogisticRegression classifier
- promptguard: Meta Llama Prompt Guard 2 (86M)
- datasentinel: Fine-tuned Mistral-based classifier
- ensemble: Union aggregation over all detector results
"""
