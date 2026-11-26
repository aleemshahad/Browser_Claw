# BrowserClaw — Performance Marketing & Growth Workflow Design

## 1. Executive Summary & Core Philosophy
**BrowserClaw** operates as an autonomous, local-first Performance Marketing and Social Media Management Agent. Built for low-resource environments (such as 4GB RAM setups), it bridges external AI agents and raw Chrome DevTools Protocol (CDP) on persistent port `9222`. 

Unlike heavy, cloud-bound automation frameworks that consume excessive resources, BrowserClaw follows a **"90% Deterministic Engine + 10% Micro-AI Guidance"** paradigm to ensure zero-token waste, high reliability, and absolute operational safety.

---

## 2. Core Operational Pipeline (The Daily Growth Loop)
The system executes a strictly sequential, single-domain daily cycle to eliminate database locks, mechanical HDD bottlenecks, and bot-detection triggers:

```
[Live Google Sheet] 
       │ (1 pending domain)
       ▼
[Ahrefs Traffic Check & Screenshot] 
       │ (Real Organic Traffic + Proof)
       ▼
[Live Sheet Update] 
       │ (Status: POSTED, Metrics Recorded)
       ▼
[Omni-Channel Broadcast] 
       │ (Traffic Proof + $20 Pricing + Direct Fiverr Link)
       ▼
[Inbound Lead Monitoring & Smart Closing]
```

---

## 3. Step-by-Step Technical Execution

### Phase 1: Pre-Flight & Policy Validation
* **Command Entry Point:** `python main.py`
* **Health Check (`--check`):** Verifies `browserclaw_control.json` policies, ensures `KILL_SWITCH` is absent, and checks that the persistent Chrome instance is active on port `9222`.
* **State Verification:** Reads `results/circuit_breaker.json` to confirm no latched breaker states exist from previous runs.

### Phase 2: Live Inventory Sync (Google Sheets)
* Connects directly to the live Google Sheet inventory.
* Pulls **exactly one (1) pending target domain** along with its baseline pricing (`$20`) and associated **Direct Fiverr Order Link**.
* Bypasses heavy static CSVs to ensure real-time collaboration readiness.

### Phase 3: Traffic Verification & Proof Generation
* Navigates the persistent browser session to `https://ahrefs.com/traffic-checker`.
* Inputs the target domain, waits for live metrics (`Organic_Traffic`, `Traffic_Value`) to render.
* Captures a clean, verifiable proof snapshot saved to `assets/proofs/traffic_<domain>.png`.
* Writes verified metrics and an updated status back into the live online Google Sheet cells.

### Phase 4: Omni-Channel Social Growth Broadcasting
* Executes structured intent flows defined in `config/flows.json` (adhering to vocabulary: `INJECT_PROMPT`, `OPEN_COMPOSER`, `TYPE_CAPTION`, `ATTACH_MEDIA`, `SUBMIT_POST`, `WAIT_UNTIL: POST_MOUNTED`).
* Publishes high-converting authority posts featuring:
  * Real Ahrefs traffic proof.
  * Verified placement perks (`Do-Follow`, `Instant Indexing`).
  * Transparent pricing (`$20`).
  * **Direct Fiverr Order Link**.

### Phase 5: Smart Reply & Lead Conversion Engine
* Continuously scans inbound comments and feed interactions for commercial intent (`price`, `interested`, `catalog`, `dm`).
* Automatically triggers contextual responses:
  * *Purchase Intent:* Replies with exact price (`$20`) + **Direct Fiverr Order Link**.
  * *Catalog Intent:* Replies with **Live Google Sheet Link** + **Direct Fiverr Order Link**.
* Logs captured leads into the Google Sheet's `Leads` tab and `results/hot_leads_crm.json`.

---

## 4. Safety Architecture & Token Optimization
* **Zero-Waste DOM Distillation:** Filters raw HTML DOM views before feeding micro-AI calls, reducing token consumption by over 95%.
* **Local UI Cache (`ui_cache.json`):** Reuses verified CSS/XPath anchors and button paths, preventing redundant LLM reasoning loops.
* **Strict Policy Enforcement (`core/policy.py`):** Validates every consequential action prior to execution; requires explicit manual re-arming if circuit breakers trip.