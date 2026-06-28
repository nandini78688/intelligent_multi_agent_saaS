import streamlit as st
import pandas as pd
import random
import time
import sys
import os

# --------------------------------------------------
# Path resolution
# --------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.abspath(os.path.join(current_dir, ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

# --- REAL BACKEND INTERFACE WITH ACTIVE SIMULATOR FALLBACK ---
try:
    from backend.all_agents import (
        SupervisorAgent, ProductResearchAgent, CompetitorAnalysisAgent,
        ReviewIntelligenceAgent, PricingOptimizationAgent, InventoryForecastAgent,
        SEOAgent, CustomerSupportRAGAgent
    )
except ImportError:
    class SupervisorAgent:
        def execute(self, q): return "analytics_agent" if "gear" in q.lower() else "pricing_agent"
    class ProductResearchAgent:
        def execute(self, k): return {"product": k, "demand_score": random.randint(85, 98), "competition": "Medium", "margin": "58%"}
    class CompetitorAnalysisAgent:
        def execute(self, p): return {"top_competitor": "boAt", "price": random.choice([699, 799, 849]), "rating": 4.3}
    class ReviewIntelligenceAgent:
        def execute(self, r): return {"sentiment": "Negative", "issue": "Battery Matrix", "confidence": 0.97}
    class PricingOptimizationAgent:
        def execute(self, cp, comp): return {"recommended_price": round((float(cp) + float(comp)) / 2, 2)}
    class InventoryForecastAgent:
        def execute(self): return {"forecast": random.randint(1100, 1400), "stockout_risk": "Low"}
    class SEOAgent:
        def execute(self, t): return {"seo_title": f"{t} | Best Seller India"}
    class CustomerSupportRAGAgent:
        def execute(self, q): return {"answer": "Replacement available within 7 days via AMZ hub guidelines."}

# --------------------------------------------------
# Page config
# --------------------------------------------------
st.set_page_config(
    page_title="Atlas — Multi-Agent Command Center",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Session state
# --------------------------------------------------
if "active_agent" not in st.session_state:
    st.session_state.active_agent = "Overview"
if "live_revenue" not in st.session_state:
    st.session_state.live_revenue = 342410.20
if "live_orders" not in st.session_state:
    st.session_state.live_orders = 1842
if "system_logs" not in st.session_state:
    st.session_state.system_logs = [
        "Cluster infrastructure initialized cleanly.",
        "SupervisorAgent polling regional marketplaces.",
        "Telemetry loop listening for live API data.",
    ]

# --------------------------------------------------
# Per-agent illustrations — layered abstract SVG art (not thin line icons).
# Each is self-contained, no external image requests, so nothing ever 404s.
# --------------------------------------------------
def illustration(kind: str, tone_hex: str, tone_soft: str) -> str:
    layers = {
        "supervisor": f"""
            <circle cx="60" cy="60" r="34" fill="{tone_soft}"/>
            <circle cx="60" cy="60" r="34" fill="none" stroke="{tone_hex}" stroke-width="1.5" stroke-dasharray="3 5"/>
            <circle cx="60" cy="32" r="6" fill="{tone_hex}"/>
            <circle cx="86" cy="76" r="6" fill="{tone_hex}" opacity="0.7"/>
            <circle cx="34" cy="76" r="6" fill="{tone_hex}" opacity="0.7"/>
            <path d="M60 38v14M82 71l-16-13M38 71l16-13" stroke="{tone_hex}" stroke-width="2" stroke-linecap="round"/>
            <circle cx="60" cy="60" r="9" fill="{tone_hex}"/>""",
        "research": f"""
            <circle cx="52" cy="52" r="26" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <circle cx="52" cy="52" r="13" fill="none" stroke="{tone_hex}" stroke-width="1.5" opacity="0.6"/>
            <path d="M71 71L90 90" stroke="{tone_hex}" stroke-width="6" stroke-linecap="round"/>
            <circle cx="46" cy="46" r="3" fill="{tone_hex}"/>""",
        "competitor": f"""
            <rect x="26" y="62" width="14" height="34" rx="2" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="1.5"/>
            <rect x="53" y="42" width="14" height="54" rx="2" fill="{tone_hex}" opacity="0.85"/>
            <rect x="80" y="24" width="14" height="72" rx="2" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="1.5"/>""",
        "review": f"""
            <circle cx="60" cy="58" r="30" fill="{tone_soft}"/>
            <path d="M44 60l11 11 23-23" stroke="{tone_hex}" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>""",
        "pricing": f"""
            <circle cx="60" cy="58" r="30" fill="{tone_soft}"/>
            <path d="M60 38v40M70 46H53a8 8 0 100 16h14a8 8 0 110 16H48" stroke="{tone_hex}" stroke-width="4" fill="none" stroke-linecap="round"/>""",
        "inventory": f"""
            <path d="M60 26l30 14v36L60 90 30 76V40z" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M30 40l30 14 30-14M60 54v36" stroke="{tone_hex}" stroke-width="2"/>""",
        "seo": f"""
            <circle cx="52" cy="52" r="24" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M69 69L92 92" stroke="{tone_hex}" stroke-width="6" stroke-linecap="round"/>
            <path d="M42 52h20M52 42v20" stroke="{tone_hex}" stroke-width="2.5" stroke-linecap="round"/>""",
        "support": f"""
            <rect x="26" y="30" width="64" height="44" rx="6" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M40 74l-6 12v-12" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M40 46h36M40 58h24" stroke="{tone_hex}" stroke-width="3" stroke-linecap="round"/>""",
        "buybox": f"""
            <path d="M60 26l32 12v26c0 18-14 28-32 32-18-4-32-14-32-32V38z" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M44 60l11 11 21-24" stroke="{tone_hex}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>""",
        "listing": f"""
            <rect x="32" y="22" width="56" height="76" rx="5" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M44 40h32M44 54h32M44 68h20" stroke="{tone_hex}" stroke-width="3" stroke-linecap="round"/>""",
        "adspend": f"""
            <path d="M26 78l18-22 14 12 22-30 14 16" fill="none" stroke="{tone_hex}" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
            <circle cx="80" cy="38" r="14" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>""",
        "scraper": f"""
            <circle cx="60" cy="58" r="11" fill="{tone_hex}"/>
            <g stroke="{tone_hex}" stroke-width="2.5" stroke-linecap="round">
                <path d="M60 30v12M60 74v12M32 58h12M76 58h12"/>
                <path d="M40 38l8.5 8.5M71.5 71.5L80 80M80 38l-8.5 8.5M48.5 71.5L40 80"/>
            </g>
            <circle cx="60" cy="58" r="26" fill="none" stroke="{tone_soft}" stroke-width="10"/>""",
        "keyword": f"""
            <circle cx="50" cy="50" r="22" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M66 66L90 90" stroke="{tone_hex}" stroke-width="6" stroke-linecap="round"/>
            <path d="M40 50h20" stroke="{tone_hex}" stroke-width="3" stroke-linecap="round"/>""",
        "trend": f"""
            <path d="M24 80l20-20 14 14 28-30" stroke="{tone_hex}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M68 38h22v22" stroke="{tone_hex}" stroke-width="5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
            <circle cx="24" cy="80" r="4" fill="{tone_hex}"/><circle cx="44" cy="60" r="4" fill="{tone_hex}"/><circle cx="58" cy="74" r="4" fill="{tone_hex}"/>""",
        "margin": f"""
            <circle cx="60" cy="58" r="32" fill="{tone_soft}" stroke="{tone_hex}" stroke-width="2"/>
            <path d="M52 46h10a7 7 0 010 14H52M55 46v-6M55 72v-6" stroke="{tone_hex}" stroke-width="3" fill="none" stroke-linecap="round"/>""",
    }
    inner = layers.get(kind, layers["supervisor"])
    return f'<svg viewBox="0 0 120 120" width="100%" height="100%">{inner}</svg>'


AGENTS_POOL = {
    "SupervisorAgent": {"icon": "supervisor", "tone": "amber",
        "desc": "Central orchestrator. Parses intent and routes execution to the right specialist agent."},
    "ProductResearchAgent": {"icon": "research", "tone": "blue",
        "desc": "Tracks category demand, margin opportunity, and competitive saturation."},
    "CompetitorAnalysisAgent": {"icon": "competitor", "tone": "blue",
        "desc": "Benchmarks pricing, ratings, and positioning against rival listings."},
    "ReviewIntelligenceAgent": {"icon": "review", "tone": "rose",
        "desc": "Runs sentiment analysis over customer feedback to surface recurring issues."},
    "PricingOptimizationAgent": {"icon": "pricing", "tone": "amber",
        "desc": "Calculates a recommended price point from cost floor and competitor data."},
    "InventoryForecastAgent": {"icon": "inventory", "tone": "green",
        "desc": "Forecasts 30-day demand and flags stockout risk before it happens."},
    "SEOAgent": {"icon": "seo", "tone": "blue",
        "desc": "Generates search-optimized titles and keyword phrases for listings."},
    "CustomerSupportRAGAgent": {"icon": "support", "tone": "green",
        "desc": "Answers buyer policy questions from a retrieval-augmented knowledge base."},
    "BuyBoxGuardAgent": {"icon": "buybox", "tone": "amber",
        "desc": "Watches active listings for unauthorized price suppression or hijacks."},
    "ListingOptimizerAgent": {"icon": "listing", "tone": "blue",
        "desc": "Tests listing copy variants to find the highest-converting metadata."},
    "AdSpendOrchestrator": {"icon": "adspend", "tone": "rose",
        "desc": "Tunes bidding strategy and reallocates ad budget across campaigns."},
    "ReviewScraperAgent": {"icon": "scraper", "tone": "green",
        "desc": "Continuously collects fresh product feedback for downstream analysis."},
    "KeywordHarvesterAgent": {"icon": "keyword", "tone": "blue",
        "desc": "Mines high-volume backend search terms relevant to each listing."},
    "TrendScoutAgent": {"icon": "trend", "tone": "amber",
        "desc": "Detects early momentum shifts in category demand before they peak."},
    "ProfitMarginGuard": {"icon": "margin", "tone": "rose",
        "desc": "Audits fee changes, tax shifts, and shipping cost drift against margin."},
}

TONES = {
    "amber": {"strong": "#F0A23A", "soft": "#3A2C16"},
    "blue":  {"strong": "#5B9DF0", "soft": "#192A40"},
    "green": {"strong": "#34D399", "soft": "#16332B"},
    "rose":  {"strong": "#E0708A", "soft": "#3A1E26"},
}

# --------------------------------------------------
# Theme — refined dark command center, single amber accent.
# Card styles are scoped to a custom class, never to a generic
# Streamlit testid, so plain layout columns are never accidentally styled.
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', -apple-system, sans-serif; }
.stApp { background: #0B0E14; color: #EDEFF3; }
section[data-testid="stSidebar"] { background-color: #0E121A; border-right: 1px solid #1D2330; }
h1, h2, h3, h4, h5, h6, label, p { color: #EDEFF3 !important; }
.block-container { padding-top: 2rem; }

.atlas-header { background: #11151E; border: 1px solid #1D2330; border-radius: 12px; padding: 26px 30px; margin-bottom: 22px; }
.atlas-title { font-size: 26px; font-weight: 800; color: #FFFFFF !important; letter-spacing: -0.5px; }
.atlas-subtitle { font-size: 13px; color: #8B95A7; margin-top: 6px; }
.status-pill {
    display:inline-flex; align-items:center; gap:6px; font-size:11px; font-weight:600;
    color:#34D399; background: rgba(52,211,153,0.1); border:1px solid rgba(52,211,153,0.35);
    padding:3px 10px; border-radius:20px;
}
.status-pill .dot { width:6px; height:6px; border-radius:50%; background:#34D399; box-shadow:0 0 6px #34D399; }

div[data-testid="stMetric"] { background: #11151E; border: 1px solid #1D2330; border-radius: 10px; padding: 14px 16px 10px; }
div[data-testid="stMetricLabel"] { color: #8B95A7 !important; font-size: 11px !important; letter-spacing: 0.5px; text-transform: uppercase; }
div[data-testid="stMetricValue"] { font-family: 'JetBrains Mono', monospace !important; font-size: 26px !important; font-weight: 600 !important; color: #F0A23A !important; }

.cyber-terminal {
    background: #080A0F; border: 1px solid #1D2330; border-left: 3px solid #34D399;
    font-family: 'JetBrains Mono', monospace; padding: 14px 16px; border-radius: 6px;
    color: #9EC9F5; font-size: 12px; line-height: 1.7; height: 110px; overflow-y: auto;
}
.cyber-terminal .ln { color: #4F596B; margin-right: 8px; }

/* Agent card -- ONE single HTML block per card, scoped class only */
.agent-card {
    background: #11151E; border: 1px solid #1D2330; border-radius: 14px;
    padding: 18px; display: flex; flex-direction: column; min-height: 250px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}
.agent-card:hover { border-color: var(--tone); transform: translateY(-2px); }
.agent-art {
    width: 100%; height: 96px; border-radius: 10px; background: var(--tone-soft);
    display:flex; align-items:center; justify-content:center; margin-bottom: 14px; overflow:hidden;
}
.agent-art svg { width: 72px; height: 72px; }
.agent-name { font-size: 15px; font-weight: 700; color: #FFFFFF !important; margin: 0 0 6px 0; }
.agent-desc { font-size: 12.5px; color: #8B95A7; line-height: 1.5; margin: 0; flex-grow: 1; }
.ready-row { display:flex; align-items:center; justify-content: space-between; margin-top: 12px; }
.ready-dot { display:inline-flex; align-items:center; gap:5px; font-size:10px; font-weight:700; color:#34D399; letter-spacing:0.4px; text-transform:uppercase; }
.ready-dot .d { width:6px; height:6px; border-radius:50%; background:#34D399; }

div.stButton > button {
    background: #161B26 !important; color: #F0A23A !important; border: 1px solid #2A3142 !important;
    font-size: 12px !important; font-weight: 600 !important; border-radius: 7px !important;
    padding: 8px 0 !important; width: 100%;
}
div.stButton > button:hover { background: #F0A23A !important; color: #0B0E14 !important; border-color: #F0A23A !important; }
div.stButton > button[kind="primary"] { background: #F0A23A !important; color: #0B0E14 !important; border: none !important; }

/* Workspace -- single unified panel, not split markdown fragments */
.workspace-header { background: #11151E; border: 1px solid #1D2330; border-radius: 12px; padding: 22px 26px; margin-bottom: 20px; }
.workspace-eyebrow { font-size: 11px; color: #F0A23A; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; }
.workspace-title { font-size: 26px; font-weight: 800; color: #FFFFFF !important; margin-top: 4px; }

.spec-card {
    background: #11151E; border: 1px solid #1D2330; border-radius: 12px; padding: 22px;
    display: flex; flex-direction: column; gap: 14px; height: 100%;
}
.spec-art { width: 64px; height: 64px; border-radius: 12px; background: var(--tone-soft); display:flex; align-items:center; justify-content:center; overflow:hidden; }
.spec-art svg { width: 46px; height: 46px; }
.spec-desc { font-size: 13.5px; color: #C7CEDA; line-height: 1.6; }

.run-card { background: #11151E; border: 1px solid #1D2330; border-radius: 12px; padding: 22px; }
.panel-label { font-size: 11px; color: #8B95A7; letter-spacing: 0.6px; text-transform: uppercase; font-weight: 700; margin-bottom: 14px; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div style="display:flex;align-items:center;gap:10px;">'
        '<div style="width:34px;height:34px;border-radius:8px;background:rgba(240,162,58,0.12);'
        'display:flex;align-items:center;justify-content:center;">'
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F0A23A" stroke-width="1.8">'
        '<path d="M12 2L4 6v6c0 5 3.5 8.5 8 10 4.5-1.5 8-5 8-10V6l-8-4z"/></svg></div>'
        '<h2 style="margin:0; font-size:18px;">Atlas Control</h2></div>',
        unsafe_allow_html=True,
    )
    st.caption("Multi-agent operations cluster")
    st.write("---")

    sidebar_options = ["Overview"] + list(AGENTS_POOL.keys())
    selected_node = st.selectbox(
        "Select agent",
        options=sidebar_options,
        index=sidebar_options.index(st.session_state.active_agent),
    )
    if selected_node != st.session_state.active_agent:
        st.session_state.active_agent = selected_node
        st.rerun()

    st.write("---")
    st.markdown("**Simulate activity**")

    if st.button("Simulate a live order", use_container_width=True):
        st.session_state.live_orders += 1
        st.session_state.live_revenue += round(random.uniform(45.50, 250.00), 2)
        log_time = time.strftime('%H:%M:%S')
        st.session_state.system_logs.insert(0, f"{log_time}  Order processed successfully.")
        st.toast("New order captured", icon="🛒")
        st.rerun()

    if st.button("Reset cluster", use_container_width=True):
        st.session_state.active_agent = "Overview"
        st.session_state.live_revenue = 342410.20
        st.session_state.live_orders = 1842
        st.session_state.system_logs = ["Manual reset triggered."]
        st.rerun()

# --------------------------------------------------
# Overview
# --------------------------------------------------
if st.session_state.active_agent == "Overview":

    st.markdown("""
    <div class="atlas-header">
        <div class="atlas-title">◆ Multi-Agent SaaS Platform</div>
        <div class="atlas-subtitle">Amazon India seller automation &nbsp;·&nbsp;
            <span class="status-pill"><span class="dot"></span>15 agents online</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Revenue run rate", f"₹{st.session_state.live_revenue:,.2f}", "+14.8%")
    m2.metric("Orders processed", f"{st.session_state.live_orders}", "+22.1%")
    m3.metric("Agents deployed", "15", "all active")
    m4.metric("Avg. accuracy", "94.2%", "Ollama engine")

    st.write("")
    st.markdown("##### Execution stream")
    log_html = "".join(
        f'<div><span class="ln">{time.strftime("%H:%M:%S") if i==0 else ""}</span>{log}</div>'
        for i, log in enumerate(st.session_state.system_logs[:4])
    )
    st.markdown(f'<div class="cyber-terminal">{log_html}</div>', unsafe_allow_html=True)

    st.write("---")
    st.markdown("### Agent fleet")
    st.caption("Click an agent to open its workspace.")

    agent_names = list(AGENTS_POOL.keys())
    for chunk_idx in range(0, len(agent_names), 3):
        chunk = agent_names[chunk_idx:chunk_idx + 3]
        grid_cols = st.columns(3)
        for sub_idx, name in enumerate(chunk):
            agent = AGENTS_POOL[name]
            tone = TONES[agent["tone"]]
            with grid_cols[sub_idx]:
                # Entire card is ONE markdown call -> no orphan div artifacts
                st.markdown(
                    f'<div class="agent-card" style="--tone:{tone["strong"]}; --tone-soft:{tone["soft"]};">'
                    f'  <div class="agent-art">{illustration(agent["icon"], tone["strong"], tone["soft"])}</div>'
                    f'  <p class="agent-name">{name}</p>'
                    f'  <p class="agent-desc">{agent["desc"]}</p>'
                    f'  <div class="ready-row"><span class="ready-dot"><span class="d"></span>Ready</span></div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                if st.button("Open workspace", key=f"btn_{name}", use_container_width=True):
                    st.session_state.active_agent = name
                    st.session_state.system_logs.insert(0, f"Opened workspace: {name}")
                    st.rerun()

# --------------------------------------------------
# Agent workspace
# --------------------------------------------------
else:
    current_agent = st.session_state.active_agent
    agent = AGENTS_POOL[current_agent]
    tone = TONES[agent["tone"]]

    st.markdown(f"""
    <div class="workspace-header">
        <div class="workspace-eyebrow">Agent workspace</div>
        <div class="workspace-title">{current_agent}</div>
    </div>
    """, unsafe_allow_html=True)

    layout_left, layout_right = st.columns([1, 1.3])

    with layout_left:
        st.markdown(
            f'<div class="spec-card" style="--tone-soft:{tone["soft"]};">'
            f'  <div class="panel-label">Specification</div>'
            f'  <div class="spec-art">{illustration(agent["icon"], tone["strong"], tone["soft"])}</div>'
            f'  <div class="spec-desc">{agent["desc"]}</div>'
            f'  <span class="ready-dot"><span class="d"></span>Ready</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    with layout_right:
        with st.container(border=False):
            st.markdown('<div class="run-card">', unsafe_allow_html=True)
            st.markdown('<div class="panel-label">Run agent</div>', unsafe_allow_html=True)

            if current_agent == "SupervisorAgent":
                query_input = st.text_input("Routing query", "Run optimization profiles on wireless audio gear")
                if st.button("Route query"):
                    with st.spinner("Resolving route..."):
                        result = SupervisorAgent().execute(query_input)
                        st.success(f"Routed to: {result}")

            elif current_agent == "ProductResearchAgent":
                target_input = st.text_input("Product / keyword", "Noise ColorFit Smartwatch")
                if st.button("Analyze demand"):
                    st.json(ProductResearchAgent().execute(target_input))

            elif current_agent == "CompetitorAnalysisAgent":
                target_input = st.text_input("Competitor brand", "boAt Wireless Earbuds")
                if st.button("Pull competitor data"):
                    st.json(CompetitorAnalysisAgent().execute(target_input))

            elif current_agent == "ReviewIntelligenceAgent":
                text_input = st.text_area("Review text", "The build is fine but the battery degrades fast.")
                if st.button("Evaluate sentiment"):
                    st.json(ReviewIntelligenceAgent().execute(text_input))

            elif current_agent == "PricingOptimizationAgent":
                cost_self = st.number_input("Your cost floor (₹)", value=899)
                cost_comp = st.number_input("Competitor price (₹)", value=799)
                if st.button("Calculate price target"):
                    result = PricingOptimizationAgent().execute(cost_self, cost_comp)
                    st.metric("Recommended price", f"₹{result['recommended_price']}")

            elif current_agent == "InventoryForecastAgent":
                if st.button("Run 30-day forecast"):
                    st.json(InventoryForecastAgent().execute())

            elif current_agent == "SEOAgent":
                term_input = st.text_input("Seed keyword", "Premium Smartwatch India")
                if st.button("Generate SEO title"):
                    result = SEOAgent().execute(term_input)
                    st.success(result["seo_title"])

            elif current_agent == "CustomerSupportRAGAgent":
                prompt_input = st.text_input("Policy question")
                if st.button("Search knowledge base"):
                    result = CustomerSupportRAGAgent().execute(prompt_input)
                    st.info(result["answer"])

            else:
                st.info("This agent is in passive monitoring mode. No manual inputs required right now.")

            st.markdown('</div>', unsafe_allow_html=True)

    st.write("---")
    if st.button("← Back to fleet overview", type="primary"):
        st.session_state.active_agent = "Overview"
        st.rerun()