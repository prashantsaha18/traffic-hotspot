"""
components.py — Reusable HTML/CSS UI component builders for the premium dashboard.
Every function returns an HTML string to pass to st.markdown(..., unsafe_allow_html=True).
"""

def kpi_card(label, value, sub="", color="#ff6d00", icon=""):
    bar_pct = 100
    return f"""
<div style="background:#111520;border:1px solid #1e2640;border-radius:14px;
     padding:18px 20px;position:relative;overflow:hidden;transition:all .2s;">
  <div style="position:absolute;top:0;left:0;width:3px;height:100%;
       background:{color};border-radius:14px 0 0 14px;"></div>
  <div style="font-size:.68rem;font-weight:700;letter-spacing:.12em;
       text-transform:uppercase;color:#546e7a;margin-bottom:8px;
       font-family:'JetBrains Mono',monospace;">{icon} {label}</div>
  <div style="font-family:'JetBrains Mono',monospace;font-size:1.9rem;
       font-weight:600;color:#eceff4;line-height:1;">{value}</div>
  <div style="font-size:.76rem;color:#546e7a;margin-top:5px;">{sub}</div>
</div>"""

def section_title(text, icon="", sub=""):
    return f"""
<div style="margin:4px 0 18px;padding-bottom:12px;border-bottom:1px solid #1e2640;">
  <div style="font-size:1.05rem;font-weight:800;letter-spacing:-.02em;color:#eceff4;">
    {icon}&nbsp; {text}
  </div>
  {"" if not sub else f'<div style="font-size:.8rem;color:#546e7a;margin-top:3px;">{sub}</div>'}
</div>"""

def badge(text, color="#ff6d00"):
    light = color + "22"
    border = color + "55"
    return f'<span style="background:{light};color:{color};border:1px solid {border};padding:2px 10px;border-radius:20px;font-size:.7rem;font-weight:700;font-family:\'JetBrains Mono\',monospace;letter-spacing:.06em;white-space:nowrap;">{text}</span>'

def risk_pill(risk):
    cmap = {"Critical":"#e53935","High":"#ff6d00","Medium":"#ffd600","Low":"#00e676"}
    return badge(risk, cmap.get(risk,"#546e7a"))

def alert_card(title, body, level="warning"):
    cmap = {"critical":"#e53935","warning":"#ff6d00","info":"#00e5ff","success":"#00e676"}
    col  = cmap.get(level,"#ff6d00")
    icon = {"critical":"🔴","warning":"⚠️","info":"ℹ️","success":"✅"}.get(level,"⚠️")
    return f"""
<div style="background:{col}0f;border-left:3px solid {col};border-radius:0 10px 10px 0;
     padding:12px 16px;margin:6px 0;">
  <div style="font-weight:700;font-size:.88rem;color:{col};margin-bottom:3px;">{icon} {title}</div>
  <div style="font-size:.82rem;color:#b0bec5;line-height:1.5;">{body}</div>
</div>"""

def stat_row(label, value, highlight=False):
    vc = "#eceff4" if highlight else "#b0bec5"
    fw = "700" if highlight else "400"
    return f"""
<div style="display:flex;justify-content:space-between;align-items:center;
     padding:8px 0;border-bottom:1px solid #1e2640;">
  <span style="font-size:.83rem;color:#546e7a;">{label}</span>
  <span style="font-family:'JetBrains Mono',monospace;font-size:.85rem;
        color:{vc};font-weight:{fw};">{value}</span>
</div>"""

def progress_bar(label, value, max_val, color="#ff6d00"):
    pct = min(int(value / max_val * 100), 100) if max_val else 0
    return f"""
<div style="margin:6px 0;">
  <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
    <span style="font-size:.78rem;color:#b0bec5;">{label}</span>
    <span style="font-family:'JetBrains Mono',monospace;font-size:.76rem;color:{color};">{value:,}</span>
  </div>
  <div style="background:#1e2640;border-radius:4px;height:5px;overflow:hidden;">
    <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,{color},{color}aa);
         border-radius:4px;transition:width .4s;"></div>
  </div>
</div>"""

def info_grid(*items):
    """Render a 2-column grid of (label, value) tuples."""
    cells = ""
    for label, value in items:
        cells += f"""
    <div style="background:#1e2640;border-radius:8px;padding:10px 14px;">
      <div style="font-size:.68rem;color:#546e7a;font-weight:600;letter-spacing:.08em;
           text-transform:uppercase;font-family:'JetBrains Mono',monospace;">{label}</div>
      <div style="font-family:'JetBrains Mono',monospace;font-size:1rem;font-weight:600;
           color:#eceff4;margin-top:4px;">{value}</div>
    </div>"""
    return f'<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:8px 0;">{cells}</div>'

def divider():
    return '<hr style="border:none;border-top:1px solid #1e2640;margin:16px 0;">'

def tag_row(*tags):
    return '<div style="display:flex;flex-wrap:wrap;gap:6px;margin:8px 0;">' + \
           "".join(f'<span style="background:#1e2640;color:#b0bec5;padding:3px 10px;border-radius:20px;font-size:.72rem;font-weight:500;">{t}</span>' for t in tags) + \
           '</div>'
