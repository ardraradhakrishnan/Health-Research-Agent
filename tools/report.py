"""
Report Builder Tool
Formats the structured research data into a readable markdown report.
"""

from datetime import datetime


EVIDENCE_ICONS = {
    "strong": "🟢",
    "moderate": "🟡",
    "emerging": "🟠",
    "anecdotal": "🔴",
}

EVIDENCE_LABELS = {
    "strong": "Strong evidence (RCT / Meta-analysis)",
    "moderate": "Moderate evidence (Cohort / Review)",
    "emerging": "Emerging evidence (Small studies)",
    "anecdotal": "Anecdotal / Expert opinion only",
}


def build_report(data: dict) -> dict:
    """
    Take structured research data from Claude and format it
    into a clean markdown report + a machine-readable dict.
    """
    condition = data.get("condition", "Unknown condition")
    overview = data.get("overview", "")
    treatments = data.get("treatments", [])
    lifestyle = data.get("lifestyle_factors", [])
    red_flags = data.get("red_flags", [])
    doctor_questions = data.get("doctor_questions", [])
    key_sources = data.get("key_sources", [])
    evidence_gaps = data.get("evidence_gaps", "")
    calming_relief = data.get("calming_relief", "")

    now = datetime.now().strftime("%d %B %Y")
    lines = []

    # ── Header ────────────────────────────────────────────────────────────────
    lines += [
        f"# Health Research Report: {condition}",
        f"*Generated {now} · For informational purposes only*",
        "",
        "---",
        "",
    ]

    # ── Red flags (always first if present) ───────────────────────────────────
    if red_flags:
        lines += [
            "## ⚠️ Seek Urgent Care If You Have:",
            "",
        ]
        for flag in red_flags:
            lines.append(f"- {flag}")
        lines += ["", "---", ""]

    # ── Calming Relief (always second, right after red flags if present) ──────────
    if calming_relief and isinstance(calming_relief, dict) and calming_relief.get("validation"):
        lines += [
            "## 🧘 Immediate Calming & Grounding Relief",
            "",
            f"💚 {calming_relief.get('validation', '')}",
            "",
        ]
        exercise_name = calming_relief.get("exercise_name", "")
        if exercise_name:
            lines.append(f"**Try this: {exercise_name}**")
            lines.append("")
        
        steps = calming_relief.get("steps", [])
        for idx, step in enumerate(steps, 1):
            lines.append(f"{idx}. {step}")
        
        if steps:
            lines.append("")
        
        lines += [
            "*Remember: You are safe. These feelings are temporary and manageable. If you need immediate support, call the **988 Suicide & Crisis Lifeline** (call or text 988).*",
            "",
            "---",
            "",
        ]

    # ── Overview ──────────────────────────────────────────────────────────────
    lines += [
        "## Overview",
        "",
        overview,
        "",
    ]

    # ── Treatment options ─────────────────────────────────────────────────────
    if treatments:
        lines += ["## Treatment Options", ""]
        for t in treatments:
            level = t.get("evidence_level", "moderate")
            icon = EVIDENCE_ICONS.get(level, "🟡")
            label = EVIDENCE_LABELS.get(level, "")
            lines += [
                f"### {icon} {t.get('name', 'Unknown treatment')}",
                f"*{label}*",
                "",
                t.get("description", ""),
                "",
            ]
            if t.get("trade_offs"):
                lines += [
                    f"**Trade-offs:** {t['trade_offs']}",
                    "",
                ]

    # ── Lifestyle factors ─────────────────────────────────────────────────────
    if lifestyle:
        lines += ["## Lifestyle & Self-Management", ""]
        for item in lifestyle:
            lines.append(f"- {item}")
        lines.append("")

    # ── Evidence gaps ─────────────────────────────────────────────────────────
    if evidence_gaps:
        lines += [
            "## What We Don't Know Yet",
            "",
            evidence_gaps,
            "",
        ]

    # ── Doctor questions ──────────────────────────────────────────────────────
    if doctor_questions:
        lines += [
            "## Questions to Ask Your Doctor",
            "",
            "*Bring this list to your next appointment:*",
            "",
        ]
        for i, q in enumerate(doctor_questions, 1):
            lines.append(f"{i}. {q}")
        lines.append("")

    # ── Sources ───────────────────────────────────────────────────────────────
    if key_sources:
        lines += ["## Key Sources", ""]
        for source in key_sources:
            lines.append(f"- {source}")
        lines.append("")

    # ── Disclaimer ────────────────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "> **Disclaimer:** This report is generated from publicly available research",
        "> and is intended to help you have more informed conversations with healthcare",
        "> professionals. It is not a substitute for medical advice, diagnosis, or",
        "> treatment. Always consult a qualified healthcare provider.",
        "",
    ]

    formatted = "\n".join(lines)

    return {
        "condition": condition,
        "formatted_report": formatted,
        "treatment_count": len(treatments),
        "doctor_questions": doctor_questions,
        "red_flags": red_flags,
        "generated_at": now,
    }


if __name__ == "__main__":
    # Quick test with dummy data
    sample = {
        "condition": "Chronic Lower Back Pain",
        "overview": "Chronic lower back pain (lasting >12 weeks) affects ~20% of adults globally. It often involves musculoskeletal, neurological, and psychological components.",
        "treatments": [
            {
                "name": "Exercise therapy",
                "evidence_level": "strong",
                "description": "Structured exercise — particularly core strengthening and aerobic activity — has the strongest evidence base for chronic LBP.",
                "trade_offs": "Requires sustained commitment; initially may cause mild soreness."
            },
            {
                "name": "Cognitive Behavioural Therapy (CBT)",
                "evidence_level": "strong",
                "description": "CBT addresses pain catastrophising and fear-avoidance patterns that amplify chronic pain perception.",
                "trade_offs": "Access and cost vary widely; may take 8–16 sessions to see results."
            },
        ],
        "lifestyle_factors": [
            "Maintain a healthy weight to reduce spinal load",
            "Avoid prolonged sitting — take movement breaks every 30 min",
            "Improve sleep posture (sleeping on side with pillow between knees)",
        ],
        "red_flags": [
            "Loss of bladder or bowel control (seek emergency care immediately)",
            "Severe pain after a fall or injury",
            "Unexplained weight loss alongside back pain",
        ],
        "doctor_questions": [
            "What is likely causing my specific back pain?",
            "Would imaging (MRI/X-ray) change my treatment plan?",
            "Should I see a physiotherapist or pain specialist?",
            "Are there any activities I should avoid entirely?",
        ],
        "key_sources": [
            "Foster NE et al. (2018). Prevention and treatment of low back pain. The Lancet.",
            "NHS UK — Low back pain and sciatica guidelines (2023)",
        ],
        "evidence_gaps": "Long-term effectiveness of many interventions beyond 1 year remains understudied."
    }
    result = build_report(sample)
    print(result["formatted_report"])
