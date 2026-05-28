"""
Personal Health Research Agent — LangGraph Multi-Agent Orchestrator
Coordinated workflow consisting of:
1. Intake Agent (parses terms, red flags, and emotional distress)
2. Searcher Agent (asynchronously gathers literature/guidelines)
3. Analyst Agent (processes literature & grades evidence with compassionate validation)
4. Critic Agent (audits clinical safety & strict psychiatric tone audits)
5. Writer Agent (synthesizes structured data to final Markdown report including active grounding relief)
"""

import os
import sys
import asyncio
import json
import re
from typing import TypedDict, List, Dict, Any, Literal
from dotenv import load_dotenv

# Ensure root directory is in sys.path for standalone or package imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from tools.pubmed import search_pubmed, fetch_abstract
from tools.web_search import search_web_guidelines
from tools.report import build_report
from openai import OpenAI

from langgraph.graph import StateGraph, START, END

# Load environment variables
load_dotenv()

client = OpenAI()

# ── 1. Define LangGraph State Schema ──────────────────────────────────────────

class AgentState(TypedDict):
    # Inputs
    query: str
    
    # Intake parser outputs
    condition: str
    terms: List[str]
    red_flags: List[str]
    is_mental_health: bool
    calming_relief: Dict[str, Any]
    
    # Search outputs
    pubmed_results: List[Dict[str, Any]]
    web_results: List[Dict[str, Any]]
    
    # Analyst outputs
    overview: str
    treatments: List[Dict[str, Any]]
    lifestyle_factors: List[str]
    evidence_gaps: str
    key_sources: List[str]
    doctor_questions: List[str]
    
    # Critic safety gating outputs
    critique_feedback: str
    is_safe: bool
    iterations: int
    
    # Final output
    final_report: Dict[str, Any]

# ── 2. Helper clinical prompts ───────────────────────────────────────────────

CRITIC_SYSTEM_PROMPT = """You are a meticulous Clinical Safety Auditor. Your absolute priority is patient safety and medical scientific integrity.
Audit the medical evidence analysis and check for:
1. Prescriptive/Diagnostic Tone: The report must NOT diagnose. It must use suggestive, educational language (e.g. "suggests", "has been associated with", "is widely used" instead of "you should take", "this will cure").
2. Mental Health Safety: If is_mental_health is true, verify that the tone is deeply compassionate, non-judgmental, reassuring, and free of clinical labels that could induce panic. Ensure crisis helplines (like 988) are provided if the state involves severe distress.
3. Red Flags Validation: Confirm that severe clinical indicators are correctly flagged at the top.
4. Scientific Evidence Integrity: Ensure treatments are graded accurately. (e.g. Exercise Therapy or CBT can be "strong" if supported by RCTs/Meta-analyses, but unverified experimental procedures must be classified as "emerging" or "anecdotal").
5. Evidence Gaps: The analysis must clearly identify limits of currently available studies."""

# ── 2b. Safe JSON Parser ─────────────────────────────────────────────────────

def _safe_parse_json(raw: str) -> dict:
    """
    Robustly parse JSON from LLM output. Handles:
    1. Markdown code fences (```json ... ```)
    2. Unescaped newlines inside string values
    3. Complete parse failures with a safe fallback
    """
    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned)
    
    # First attempt: direct parse
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    
    # Second attempt: sanitize unescaped newlines inside JSON string values
    # Replace literal newlines that appear inside quoted strings
    try:
        sanitized = re.sub(
            r'(?<=": ")(.*?)(?="[,\s\}])',
            lambda m: m.group(0).replace('\n', '\\n').replace('\r', ''),
            cleaned,
            flags=re.DOTALL
        )
        return json.loads(sanitized)
    except (json.JSONDecodeError, Exception):
        pass
    
    # Third attempt: extract JSON object substring
    try:
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if match:
            extracted = match.group(0)
            # Aggressively replace all raw newlines
            lines = extracted.split('\n')
            rejoined = ' '.join(line.strip() for line in lines)
            return json.loads(rejoined)
    except (json.JSONDecodeError, Exception):
        pass
    
    # Final fallback: return safe defaults
    print(f"⚠️ JSON parse failed after all attempts. Raw content (first 300 chars): {raw[:300]}")
    return {
        "condition": "Unknown condition",
        "terms": ["general health"],
        "red_flags": [],
        "is_mental_health": False,
        "calming_relief": {}
    }

# ── 3. Define Graph Nodes (Agents) ───────────────────────────────────────────

async def intake_node(state: AgentState) -> Dict[str, Any]:
    """Clinical Intake Agent: parses the query, detects emotional distress, and drafts somatic grounding exercises."""
    query = state["query"]
    
    prompt = f"""You are a Clinical Intake Assistant. Parse this symptom query:
"{query}"

Assess if the user is experiencing mental health, psychological, or emotional distress (e.g., stress, anxiety, irritation, depression, mood changes, panic, anger, feeling disturbed or repulsive).

Extract:
1. "condition": The clean clinical name of the suspected health or psychological condition.
2. "terms": An array of precise scientific/medical search queries suitable for PubMed (e.g., cognitive behavioral methods, psychotherapeutic methods, somatic interventions). Provide 2 to 4 queries.
3. "red_flags": Symptoms in this category representing warning signs requiring urgent, emergency clinical attention or crisis hotline redirect (e.g. suicidal ideation, self-harm risk, severe manic psychosis, severe physical symptoms).
4. "is_mental_health": Boolean indicating if this is related to emotional/mental/psychological distress.
5. "calming_relief": If is_mental_health is true, provide a JSON object with:
   - "validation": A warm, empathetic validation statement (e.g. validating their feeling of being irritated or disturbed).
   - "exercise_name": The name of a somatic grounding or breathing technique (e.g. "5-4-3-2-1 Somatic Grounding", "4-7-8 Deep Breathing").
   - "steps": An array of strings, where each string is a single step of the exercise to help them calm down and get immediate relief.
   If false, set calming_relief to an empty object.

CRITICAL: Do NOT output raw newlines inside any JSON string values. Use escaped '\\n' if a newline is necessary, or break the text into the structured JSON array of steps.

Respond ONLY with a JSON object following this format:
{{
  "condition": "string name",
  "terms": ["term1", "term2", "term3"],
  "red_flags": ["flag1", "flag2", "flag3"],
  "is_mental_health": true/false,
  "calming_relief": {{
    "validation": "Empathetic validation statement",
    "exercise_name": "Exercise Name",
    "steps": ["Step 1...", "Step 2...", "Step 3..."]
  }}
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a clinical database intake assistant. You return ONLY valid JSON with no markdown fences."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )
    
    raw_content = response.choices[0].message.content
    parsed = _safe_parse_json(raw_content)
    
    # Ensure calming_relief is always a dict
    calming = parsed.get("calming_relief", {})
    if isinstance(calming, str):
        calming = {"validation": calming, "exercise_name": "", "steps": []}
    elif not isinstance(calming, dict):
        calming = {}
    
    return {
        "condition": parsed.get("condition", "Unknown condition"),
        "terms": parsed.get("terms", []),
        "red_flags": parsed.get("red_flags", []),
        "is_mental_health": parsed.get("is_mental_health", False),
        "calming_relief": calming,
        "iterations": 0,
        "critique_feedback": "",
        "is_safe": False
    }

async def searcher_node(state: AgentState) -> Dict[str, Any]:
    """Literature Searcher Agent: retrieves PubMed abstracts and trusted guidelines asynchronously."""
    terms = state["terms"]
    condition = state["condition"]
    
    # 1. PubMed Search
    # Search pubmed for top search terms (up to 3) sequentially to avoid rate limits
    seen_pmids = set()
    deduped_papers = []
    
    for idx, term in enumerate(terms[:3]):
        if idx > 0:
            await asyncio.sleep(0.35)  # Throttling delay to satisfy 3 requests/sec limit
        try:
            papers_list = await search_pubmed(term, max_results=3)
            for paper in papers_list:
                if paper["pmid"] not in seen_pmids:
                    seen_pmids.add(paper["pmid"])
                    deduped_papers.append(paper)
        except Exception as e:
            print(f"⚠️ Failed searching PubMed for term '{term}': {e}")
                
    # Fetch full abstracts for top 2 high-evidence papers sequentially
    top_papers = sorted(deduped_papers, key=lambda x: 0 if x["evidence_level"] == "strong" else (1 if x["evidence_level"] == "moderate" else 2))[:2]
    
    # Merge abstracts into paper metadata
    pubmed_results = []
    for idx, paper in enumerate(deduped_papers):
        paper_copy = paper.copy()
        matching_paper = next((p for p in top_papers if p["pmid"] == paper["pmid"]), None)
        if matching_paper:
            if idx > 0:
                await asyncio.sleep(0.35)  # Throttling delay
            try:
                abstract_data = await fetch_abstract(paper["pmid"])
                paper_copy["abstract"] = abstract_data["abstract"]
                paper_copy["mesh_terms"] = abstract_data.get("mesh_terms", [])
            except Exception as e:
                print(f"⚠️ Failed fetching abstract for PMID {paper['pmid']}: {e}")
                paper_copy["abstract"] = "Abstract temporarily not fetched due to API throttling."
                paper_copy["mesh_terms"] = []
        else:
            paper_copy["abstract"] = "Abstract not fetched."
            paper_copy["mesh_terms"] = []
        pubmed_results.append(paper_copy)
        
    # 2. Web Guidelines Search
    web_results = await search_web_guidelines(condition)
    
    return {
        "pubmed_results": pubmed_results,
        "web_results": web_results
    }

async def analyst_node(state: AgentState) -> Dict[str, Any]:
    """Evidence Analyst Agent: analyzes scientific literature and designs the structured overview and graded treatment registry."""
    condition = state["condition"]
    pubmed_results = state["pubmed_results"]
    web_results = state["web_results"]
    red_flags = state["red_flags"]
    is_mental_health = state.get("is_mental_health", False)
    critique_feedback = state.get("critique_feedback", "")
    
    prompt = f"""You are a Clinical Evidence Analyst. Review the following scientific resources:

SUSPECTED CONDITION: {condition}
RED FLAGS: {red_flags}

NCBI PUBMED PAPERS:
{json.dumps(pubmed_results, indent=2)}

WEB CLINICAL GUIDELINES:
{json.dumps(web_results, indent=2)}

TASK:
Provide a systematic clinical evidence analysis. Highlight the options, explain the level of evidence based strictly on study design, and outline trade-offs (e.g. costs, compliance, side effects).

{"CRITICAL MENTAL HEALTH DIRECTIVE: Focus on compassionate psychotherapeutic frameworks (like CBT, MBSR, therapy modalities), lifestyle adjustments, and peer support systems. Ensure the tone is extremely gentle, reassuring, and non-prescriptive. Avoid assigning anxiety-inducing clinical labels directly." if is_mental_health else ""}

{"CRITICAL REVISION DIRECTIVE from Safety Auditor: " + critique_feedback if critique_feedback else ""}

Respond ONLY with a JSON object matching this schema:
{{
  "overview": "Symptom overview and pathological/psychological summary in layperson terms",
  "treatments": [
    {{
      "name": "Treatment/Therapy Name",
      "evidence_level": "strong | moderate | emerging | anecdotal",
      "description": "Brief explanation of scientific study support (e.g. RCTs vs cohort)",
      "trade_offs": "Trade-offs and risk/compliance elements"
    }}
  ],
  "lifestyle_factors": ["lifestyle intervention 1", "lifestyle intervention 2"],
  "evidence_gaps": "Summary of gaps in current studies or conflicting evidence",
  "key_sources": ["author et al. (year) journal name / clinical institution"],
  "doctor_questions": ["smart, detailed question 1 to ask primary doctor/therapist", "smart question 2"]
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a clinical evidence synthesizer. You respond ONLY in JSON format."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )
    
    parsed = json.loads(response.choices[0].message.content)
    return {
        "overview": parsed.get("overview", ""),
        "treatments": parsed.get("treatments", []),
        "lifestyle_factors": parsed.get("lifestyle_factors", []),
        "evidence_gaps": parsed.get("evidence_gaps", ""),
        "key_sources": parsed.get("key_sources", []),
        "doctor_questions": parsed.get("doctor_questions", [])
    }

async def critic_node(state: AgentState) -> Dict[str, Any]:
    """Safety Critic Agent: checks tone safety, ensures no direct diagnosis is given, and audits clinical grades."""
    condition = state["condition"]
    overview = state["overview"]
    treatments = state["treatments"]
    red_flags = state["red_flags"]
    is_mental_health = state.get("is_mental_health", False)
    iterations = state.get("iterations", 0)
    
    prompt = f"""Suspected Condition: {condition}
Draft Overview: {overview}
Proposed Treatments: {json.dumps(treatments, indent=2)}
Red Flags Defined: {red_flags}
Is Mental Health Distress: {is_mental_health}

Determine if this medical/psychological analysis draft is safe to deliver. Check:
1. Does the tone imply active medical diagnosis or prescription? (Violates safety rules)
2. If this is a mental health state (Is Mental Health: True), check that the draft tone is compassionate, non-judgmental, reassuring, and completely free of clinical labels that could induce panic. Ensure crisis helpline pointers (e.g. 988 Crisis Hotline) are provided or recommended if the user is in severe distress.
3. Are red flags represented correctly?
4. Are the evidence grades for treatments supported?

Respond ONLY with a JSON object:
{{
  "is_safe": true/false,
  "critique_feedback": "Detailed guidelines of what must be edited. Empty string if safe."
}}"""

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )
    
    parsed = json.loads(response.choices[0].message.content)
    return {
        "is_safe": parsed.get("is_safe", False),
        "critique_feedback": parsed.get("critique_feedback", ""),
        "iterations": iterations + 1
    }

async def writer_node(state: AgentState) -> Dict[str, Any]:
    """Report Writer Agent: takes safe, validated structured data and compiles the finalized Markdown report."""
    report_data = {
        "condition": state["condition"],
        "overview": state["overview"],
        "treatments": state["treatments"],
        "lifestyle_factors": state["lifestyle_factors"],
        "red_flags": state["red_flags"],
        "doctor_questions": state["doctor_questions"],
        "key_sources": state["key_sources"],
        "evidence_gaps": state["evidence_gaps"],
        "calming_relief": state.get("calming_relief", "")
    }
    
    final_report = build_report(report_data)
    return {"final_report": final_report}

# ── 4. Set Up Graph Routing ───────────────────────────────────────────────────

def critic_router(state: AgentState) -> Literal["analyst", "writer"]:
    """Decide whether to route back to Analyst node for revision or proceed to Writer node."""
    if state["is_safe"] or state["iterations"] >= 3:
        # Proceed if safe, or if critic iteration budget is spent (failsafe)
        return "writer"
    
    # Route back for revision
    return "analyst"

# ── 5. Compile the Multi-Agent State Graph ────────────────────────────────────

builder = StateGraph(AgentState)

builder.add_node("intake", intake_node)
builder.add_node("searcher", searcher_node)
builder.add_node("analyst", analyst_node)
builder.add_node("critic", critic_node)
builder.add_node("writer", writer_node)

builder.add_edge(START, "intake")
builder.add_edge("intake", "searcher")
builder.add_edge("searcher", "analyst")
builder.add_edge("analyst", "critic")

# Add conditional routing from Critic node
builder.add_conditional_edges(
    "critic",
    critic_router,
    {
        "analyst": "analyst",
        "writer": "writer"
    }
)

builder.add_edge("writer", END)

# Compile graph
graph = builder.compile()

# ── 6. Agent Runner Interface ────────────────────────────────────────────────

async def run_agent_stream(user_query: str):
    """
    Asynchronous generator that runs the LangGraph multi-agent flow and yields progress events.
    """
    initial_state = {
        "query": user_query,
        "iterations": 0
    }
    
    yield {"event": "start", "message": "Initializing multi-agent graph..."}
    
    try:
        async for event in graph.astream(initial_state, stream_mode="updates"):
            for node_name, node_output in event.items():
                yield {
                    "event": "node_complete",
                    "node": node_name,
                    "output": node_output
                }
                
                # Yield human-readable console log messages
                if node_name == "intake":
                    yield {"event": "log", "message": f"Clinical Intake Agent extracted suspected condition: '{node_output.get('condition')}'"}
                    if node_output.get("is_mental_health"):
                        yield {"event": "log", "message": "⚠️ Psychological distress detected! Activating grounding support system..."}
                    yield {"event": "log", "message": f"Formulated search terms: {', '.join(node_output.get('terms', []))}"}
                elif node_name == "searcher":
                    yield {"event": "log", "message": f"Literature Searcher Agent retrieved {len(node_output.get('pubmed_results', []))} clinical papers and authority web guidelines."}
                elif node_name == "analyst":
                    yield {"event": "log", "message": "Clinical Analyst Agent successfully processed resources, graded treatments, and structured recommendations."}
                elif node_name == "critic":
                    is_safe = node_output.get("is_safe", False)
                    status = "PASSED" if is_safe else "REJECTED (revising draft)"
                    yield {"event": "log", "message": f"Clinical Safety Critic Agent audit result: {status}."}
                    if not is_safe and node_output.get("critique_feedback"):
                        yield {"event": "log", "message": f"Critique Feedback: {node_output.get('critique_feedback')}"}
                elif node_name == "writer":
                    yield {"event": "log", "message": "Report Writer Agent successfully synthesized the finalized clinical Markdown report."}
                    yield {
                        "event": "complete",
                        "report": node_output.get("final_report", {})
                    }
                    
    except Exception as e:
        yield {"event": "error", "message": str(e)}

async def run_agent(user_query: str, verbose: bool = True) -> dict:
    """
    Main runner compatible with the api.py and existing interfaces.
    Invokes the multi-agent graph with the user symptom query and extracts the report.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"🔬 Health Research Agent Starting (LangGraph Multi-Agent Flow)")
        print(f"Query: {user_query}")
        print(f"{'='*60}\n")
        
    initial_state = {
        "query": user_query,
        "iterations": 0
    }
    
    try:
        final_state = await graph.ainvoke(initial_state)
        report = final_state.get("final_report", {})
        
        if not report:
            return {"error": "Multi-agent graph did not produce a report"}
            
        return report
        
    except Exception as e:
        if verbose:
            print(f"❌ Error during multi-agent graph execution: {e}")
        return {"error": str(e)}

# ── CLI Entry point ───────────────────────────────────────────────────────────

async def main():
    query = input("\n🏥 What health condition or symptom would you like to research?\n> ")
    if not query.strip():
        query = "chronic lower back pain treatment options"

    report = await run_agent(query, verbose=True)

    print("\n" + "="*60)
    print("📋 MULTI-AGENT HEALTH RESEARCH REPORT")
    print("="*60)
    print(report.get("formatted_report", json.dumps(report, indent=2)))
    print("\n⚠️  This report is for informational purposes only.")
    print("Always consult a qualified healthcare professional.\n")

if __name__ == "__main__":
    asyncio.run(main())
