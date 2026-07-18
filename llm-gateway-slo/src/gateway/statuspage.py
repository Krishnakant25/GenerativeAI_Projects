"""Self-rendered public status page (DECISIONS.md D7 (a)).

Plain server-rendered HTML with inline CSS — no template engine, no external assets, so the page
is dependency-free and can be served even when the data plane is degraded. The numbers are the
product (ARCHITECTURE.md §6), so the layout is functional, not decorative: SLO compliance first,
then traffic, per-provider health, and the incident log.
"""

from __future__ import annotations

import html
from datetime import UTC, datetime

from gateway.analytics import Summary
from gateway.config import SLOSettings
from gateway.incidents import Incident

_CSS = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 2rem 1rem;
       max-width: 900px; margin-inline: auto; }
h1 { margin: 0 0 .25rem; font-size: 1.6rem; }
h2 { margin: 2rem 0 .5rem; font-size: 1.1rem; border-bottom: 1px solid #8883; padding-bottom: .3rem; }
.sub { opacity: .6; font-size: .85rem; margin-bottom: 1.5rem; }
table { width: 100%; border-collapse: collapse; margin: .5rem 0; }
th, td { text-align: left; padding: .45rem .6rem; border-bottom: 1px solid #8882; }
th { font-weight: 600; opacity: .7; font-size: .8rem; text-transform: uppercase; letter-spacing: .03em; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.pill { display: inline-block; padding: .15rem .55rem; border-radius: 999px; font-size: .8rem;
        font-weight: 600; }
.ok { background: #1a7f3722; color: #1a7f37; }
.bad { background: #c0392b22; color: #c0392b; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .75rem; }
.card { border: 1px solid #8883; border-radius: 8px; padding: .8rem 1rem; }
.card .v { font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
.card .k { opacity: .6; font-size: .8rem; }
.muted { opacity: .55; }
"""


def _pill(ok: bool, text: str) -> str:
    return f'<span class="pill {"ok" if ok else "bad"}">{html.escape(text)}</span>'


def _card(value: str, key: str) -> str:
    return f'<div class="card"><div class="v">{value}</div><div class="k">{html.escape(key)}</div></div>'


def render(summary: Summary, slo: SLOSettings, incidents: list[Incident]) -> str:
    avail_ok = summary.availability >= slo.availability_target
    # Only grade latency once there's data.
    lat_ok = summary.latency_p95_ms <= slo.latency_p95_ms or summary.success == 0
    overall_ok = avail_ok and lat_ok
    now = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")

    rows = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>llm-gateway-slo — status</title>",
        f"<style>{_CSS}</style></head><body>",
        "<h1>llm-gateway-slo &mdash; status "
        + _pill(overall_ok, "operational" if overall_ok else "degraded")
        + "</h1>",
        f"<div class='sub'>window: last {slo.window_days} days &middot; generated {now} &middot; "
        f"{summary.valid_requests} valid requests</div>",
    ]

    # SLO compliance
    rows.append("<h2>SLOs</h2><table><tr><th>Objective</th><th>Target</th><th>Measured</th>"
                "<th>Status</th></tr>")
    rows.append(
        f"<tr><td>Availability</td><td class='num'>{slo.availability_target:.2%}</td>"
        f"<td class='num'>{summary.availability:.2%}</td><td>{_pill(avail_ok, 'met' if avail_ok else 'missed')}</td></tr>"
    )
    lat_measured = f"{summary.latency_p95_ms:.0f} ms" if summary.success else "—"
    rows.append(
        f"<tr><td>Latency p95</td><td class='num'>&lt; {slo.latency_p95_ms:.0f} ms</td>"
        f"<td class='num'>{lat_measured}</td><td>{_pill(lat_ok, 'met' if lat_ok else 'missed')}</td></tr>"
    )
    rows.append("</table>")

    # Traffic
    rows.append("<h2>Traffic</h2><div class='grid'>")
    rows.append(_card(str(summary.total), "requests"))
    rows.append(_card(str(summary.success), "successful"))
    rows.append(_card(str(summary.provider_error), "provider errors"))
    rows.append(_card(str(summary.client_error), "rejected (policy)"))
    rows.append(_card(str(summary.shed), "shed (overload)"))
    rows.append(_card(f"{summary.cache_hit_ratio:.0%}", "cache hit rate"))
    rows.append(_card(f"{summary.fallback_used}", "served via fallback"))
    rows.append(_card(f"${summary.cost_usd_total:.4f}", "cost (window)"))
    rows.append(_card(f"{summary.tokens_saved:,}", "tokens saved by cache"))
    rows.append("</div>")

    # Latency
    rows.append("<h2>Latency (successful responses)</h2><div class='grid'>")
    rows.append(_card(f"{summary.latency_p50_ms:.0f} ms", "p50"))
    rows.append(_card(f"{summary.latency_p95_ms:.0f} ms", "p95"))
    rows.append(_card(f"{summary.latency_p99_ms:.0f} ms", "p99"))
    rows.append("</div>")

    # Per-provider
    rows.append("<h2>Providers</h2><table><tr><th>Provider</th><th>Served</th>"
                "<th>p95 latency</th><th>Cost</th></tr>")
    if summary.providers:
        for p in summary.providers:
            rows.append(
                f"<tr><td>{html.escape(p.provider)}</td><td class='num'>{p.served}</td>"
                f"<td class='num'>{p.latency_p95_ms:.0f} ms</td>"
                f"<td class='num'>${p.cost_usd:.4f}</td></tr>"
            )
    else:
        rows.append("<tr><td colspan='4' class='muted'>No successful traffic in the window.</td></tr>")
    rows.append("</table>")

    # Incidents
    rows.append("<h2>Incident history</h2>")
    if incidents:
        rows.append("<table><tr><th>Date</th><th>Severity</th><th>Incident</th></tr>")
        for inc in incidents:
            rows.append(
                f"<tr><td>{html.escape(inc.date)}</td><td>{html.escape(inc.severity)}</td>"
                f"<td>{html.escape(inc.title)}<br><span class='muted'>{html.escape(inc.summary)}</span></td></tr>"
            )
        rows.append("</table>")
    else:
        rows.append("<p class='muted'>No incidents recorded. Postmortems appear here as they are "
                    "written (they are part of the product, not hidden).</p>")

    rows.append("</body></html>")
    return "".join(rows)
