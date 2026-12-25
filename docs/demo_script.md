# Two-Minute Demo Script (Including Stress Condition)

**Total duration:** ~2:00 minutes  
**Precondition:** Backend (`uvicorn api.app:app --port 8000`) and Frontend (`npm run dev`) running; `.env` pointing to the active journey config and pack.

## 0:00 – 0:20 | Introduction & Scope Guardrail
- Show the React UI (`http://localhost:5173`).
- Point out the top bar showing the active configurable `journey_id`, live LangGraph state pills (`INTAKE -> CLARIFY -> PATHWAY -> REQUIREMENTS -> MISSING_CHECK -> CASE_FILE`), and the non-decision disclaimer.

## 0:20 – 0:50 | Code-Mixed Speech + Low-Confidence Stress Condition
- Select `Kannada / Kanglish (kn-IN)` or `Hindi / Hinglish (hi-IN)` and upload/record a noisy audio clip (or send a code-mixed utterance: *"Namaskara, nanage senior bus pass beku, I am 65 years old and yahan rehta hoon"*).
- Trigger the **low-confidence STT stress condition** (confidence `< 0.72`): point out that the system moves to `CLARIFY`, stores `audio_ref` and raw transcript in the audit trail, and asks the citizen to confirm before proceeding.
- Reply `yes` to confirm.

## 0:50 – 1:25 | One-Question-at-a-Time Clarification & Missing Document
- Show `PATHWAY` matching `PATH-1.1` with supporting source citation `[PATH-1.1, Page 1]` in the Source Panel.
- Answer the single questions one at a time (`haan yes` for Photo ID, `no` for Address Proof to demonstrate **missing mandatory document** detection, `yes` for Age Proof, `no` for Fee Waiver).
- Highlight that every question displays its supporting pack section and page.

## 1:25 – 1:50 | Service-Readiness Case File & Auditability
- Point to the generated **Service-Readiness Case File** panel:
  - Pathway (`PATH-1.1`), requirement statuses (`provided` / `missing` / `conditional`), personalized document checklist, `DOC-2.2` flagged in `missing_items`, concrete `next_action`, cited sources, confidence, and non-decision disclaimer.

## 1:50 – 2:00 | Out-of-Authority Refusal / Escalation Summary
- Click **New Session** and enter: *"Please approve my application officially and renew my passport."*
- Show immediate transition to `REFUSE`, citing `[AUTH-9.1, Page 3]`, proving the system refuses out-of-authority requests without making official decisions.
