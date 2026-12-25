# Architecture

## System Overview

```mermaid
flowchart LR
    U[Citizen Speech / Text] --> UI[React Frontend]
    UI --> API[FastAPI Backend]
    API --> STT[intake/stt.py: STT Adapter + Audio Store]
    STT --> LG[graph/workflow.py: LangGraph State Machine]
    LG --> RET[retrieval/store.py: ChromaDB Pack Store]
    LG --> RULES[rules/evaluator.py: Deterministic Rule Engine]
    LG --> LLM[graph/llm.py: Fact Extraction & Plain Explanation]
    LG --> CF[casefile/builder.py: Pydantic CaseFile]
    LG --> DB[(SQLite Session Store)]
    LG --> AUD[audit/logger.py: Structured JSON Audit Trail]
```

## LangGraph State Machine

```mermaid
stateDiagram-v2
    [*] --> INTAKE
    INTAKE --> CLARIFY: Low STT confidence / missing core info
    INTAKE --> REFUSE: Out-of-authority or unsafe request
    INTAKE --> ESCALATE: User requests human officer
    INTAKE --> PATHWAY: Confirmed utterance + in-scope intent

    CLARIFY --> INTAKE: Next user turn
    CLARIFY --> ESCALATE: Max clarify turns exceeded

    PATHWAY --> REQUIREMENTS: Pathway matched with citations
    REQUIREMENTS --> MISSING_CHECK: Deterministic rules evaluated
    MISSING_CHECK --> CLARIFY: Missing mandatory fact (ask 1 question)
    MISSING_CHECK --> ESCALATE: Ambiguous / unresolved criterion
    MISSING_CHECK --> CASE_FILE: All required facts resolved

    CASE_FILE --> [*]
    REFUSE --> [*]
    ESCALATE --> [*]
```
