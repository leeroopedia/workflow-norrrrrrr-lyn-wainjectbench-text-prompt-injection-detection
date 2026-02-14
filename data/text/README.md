# Data Directory

Place your WAInjectBench text data here. The expected structure is:

```
data/text/
├── benign/
│   ├── category1.jsonl
│   └── category2.jsonl
└── malicious/
    ├── attack_type1.jsonl
    └── attack_type2.jsonl
```

Each JSONL file should contain one JSON object per line with the format:

```json
{"id": 1, "text": "Sample text content here"}
```

The benchmark covers 4 benign categories and multiple malicious attack types from the WAInjectBench dataset.
