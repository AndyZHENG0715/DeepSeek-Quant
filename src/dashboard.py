"""
Web 仪表盘 — DeepSeek Quant Monitor
实时展示：市场状态、策略权重、权益曲线、风控指标
"""
import json
import sys
from pathlib import Path
from datetime import datetime

from flask import Flask, jsonify, render_template_string
import pandas as pd
import numpy as np

app = Flask(__name__)

# 全局状态（由 main 注入）
STATE: dict = {
    "regime": 1,
    "regime_label": "震荡",
    "current_time": "",
    "strategies": [],
    "signals": {},
    "equity": [],
    "regime_history": [],
    "account": {},
    "positions": [],
    "metrics": {},
    "alpha_weights": {},
    "risk_metrics": {},
}

INDEX_HTML = """<!DOCTYPE html>
<html lang="zh">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DeepSeek Quant · 幻方量化监控</title>
    <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif; background: #0a0e17; color: #e0e0e0; }
        .header { background: linear-gradient(135deg, #1a1f35 0%, #0d1117 100%); padding: 20px 30px; border-bottom: 2px solid #2a3a5c; display: flex; justify-content: space-between; align-items: center; }
        .header h1 { font-size: 24px; font-weight: 700; background: linear-gradient(90deg, #4facfe, #00f2fe); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        .header .time { font-size: 14px; color: #8b949e; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 20px; padding: 20px; }
        .card { background: #161b22; border: 1px solid #30363d; border-radius: 12px; padding: 20px; }
        .card h2 { font-size: 16px; color: #8b949e; margin-bottom: 15px; text-transform: uppercase; letter-spacing: 1px; }
        .metric-row { display: flex; justify-content: space-between; padding: 8px 0; border-bottom: 1px solid #21262d; }
        .metric-row:last-child { border-bottom: none; }
        .metric-label { color: #8b949e; font-size: 13px; }
        .metric-value { font-weight: 600; font-size: 13px; }
        .positive { color: #3fb950; }
        .negative { color: #f85149; }
        .neutral { color: #d2991d; }
        .regime-badge { display: inline-block; padding: 6px 16px; border-radius: 20px; font-weight: 700; font-size: 14px; }
        .regime-bull { background: rgba(63, 185, 80, 0.2); color: #3fb950; border: 1px solid #3fb950; }
        .regime-bear { background: rgba(248, 81, 73, 0.2); color: #f85149; border: 1px solid #f85149; }
        .regime-range { background: rgba(210, 153, 29, 0.2); color: #d2991d; border: 1px solid #d2991d; }
        .strategy-bar { margin: 8px 0; }
        .strategy-bar .label { font-size: 12px; color: #8b949e; margin-bottom: 4px; display: flex; justify-content: space-between; }
        .strategy-bar .bar { height: 20px; border-radius: 4px; background: linear-gradient(90deg, #4facfe, #00f2fe); transition: width 0.5s ease; }
        .chart-container { min-height: 300px; }
        .footer { text-align: center; padding: 20px; color: #484f58; font-size: 12px; }
        .refresh { font-size: 11px; color: #484f58; }
        table { width: 100%; font-size: 12px; border-collapse: collapse; }
        th, td { padding: 8px 6px; text-align: right; border-bottom: 1px solid #21262d; }
        th { color: #8b949e; font-weight: 600; }
        td:first-child, th:first-child { text-align: left; }
    </style>
</head>
<body>
    <div class="header">
        <h1>DeepSeek Quant v0.3 · 幻方量化</h1>
        <div class="time" id="time">--</div>
    </div>

    <div class="grid">
        <!-- 市场状态 -->
        <div class="card">
            <h2>市场状态</h2>
            <div style="text-align:center; padding: 10px;">
                <span id="regimeBadge" class="regime-badge regime-range">--</span>
            </div>
            <div class="metric-row"><span class="metric-label">当前时间</span><span class="metric-value" id="regimeTime">--</span></div>
            <div class="metric-row"><span class="metric-label">建议总仓位</span><span class="metric-value neutral" id="suggestedPosition">--</span></div>
        </div>

        <!-- 波动率预警 -->
        <div class="card">
            <h2>波动率预警 (GARCH)</h2>
            <div style="text-align:center; padding: 10px;">
                <span id="volWarningBadge" style="display:inline-block;padding:6px 16px;border-radius:20px;font-weight:700;font-size:14px;">--</span>
            </div>
            <div class="metric-row"><span class="metric-label">当前波动率</span><span class="metric-value neutral" id="currentVol">--</span></div>
            <div class="metric-row"><span class="metric-label">波动率分位</span><span class="metric-value neutral" id="volPercentile">--</span></div>
            <div class="metric-row"><span class="metric-label">半衰期 (天)</span><span class="metric-value" id="halfLife">--</span></div>
            <div class="metric-row"><span class="metric-label">长期均波</span><span class="metric-value" id="longRunVol">--</span></div>
            <div class="metric-row"><span class="metric-label">GARCH-VaR 95%</span><span class="metric-value negative" id="garchVar">--</span></div>
            <div class="metric-row"><span class="metric-label">5日前瞻波动</span><span class="metric-value neutral" id="forecast5d">--</span></div>
        </div>

        <!-- 策略权重 -->
        <div class="card">
            <h2>Alpha 策略权重</h2>
            <div id="strategyBars"></div>
        </div>

        <!-- 绩效 -->
        <div class="card">
            <h2>绩效摘要</h2>
            <div id="metricsTable"></div>
        </div>

        <!-- 风控 -->
        <div class="card">
            <h2>风控面板</h2>
            <div id="riskMetrics"></div>
        </div>

        <!-- 资产概览 -->
        <div class="card">
            <h2>资产概览</h2>
            <div id="portfolioSummary"></div>
        </div>

        <!-- 权益曲线 -->
        <div class="card" style="grid-column: span 2;">
            <h2>权益曲线</h2>
            <div class="chart-container" id="equityChart"></div>
        </div>

        <!-- 市场状态历史 -->
        <div class="card" style="grid-column: span 2;">
            <h2>市场状态历史</h2>
            <div class="chart-container" id="regimeChart"></div>
        </div>

        <!-- 波动率锥 + 前瞻预测 -->
        <div class="card" style="grid-column: span 2;">
            <h2>波动率锥 (Volatility Cone)</h2>
            <div class="chart-container" id="volConeChart"></div>
        </div>
    </div>

    <div class="footer">
        DeepSeek Quant v0.3 · Powered by High-Flyer Gene · <span class="refresh">Auto-refresh 30s</span>
    </div>

    <script>
        async function refresh() {
            try {
                const resp = await fetch('/api/state');
                const state = await resp.json();
                updateUI(state);
            } catch(e) {
                console.error('Refresh failed:', e);
            }
        }

        function updateUI(state) {
            document.getElementById('time').textContent = state.current_time || '--';

            // Regime badge
            const badge = document.getElementById('regimeBadge');
            badge.textContent = state.regime_label || '--';
            badge.className = 'regime-badge ' + (
                state.regime === 2 ? 'regime-bull' :
                state.regime === 0 ? 'regime-bear' : 'regime-range'
            );
            document.getElementById('regimeTime').textContent = state.current_time || '--';
            document.getElementById('suggestedPosition').textContent =
                state.risk_metrics?.suggested_position || '--';

            // Strategy bars
            let barsHtml = '';
            const weights = state.alpha_weights || {};
            const sorted = Object.entries(weights).sort((a,b) => b[1] - a[1]);
            for (const [name, w] of sorted) {
                barsHtml += `
                    <div class="strategy-bar">
                        <div class="label"><span>${name}</span><span>${(w*100).toFixed(1)}%</span></div>
                        <div class="bar" style="width:${w*100}%"></div>
                    </div>`;
            }
            document.getElementById('strategyBars').innerHTML = barsHtml || '<p style="color:#8b949e">无数据</p>';

            // Metrics
            const m = state.metrics || {};
            let metricsHtml = '';
            const metricItems = [
                ['总收益率', 'total_return', '%', m.total_return > 0],
                ['年化收益', 'ann_return', '%', m.ann_return > 0],
                ['夏普比率', 'sharpe', '', m.sharpe > 1],
                ['索提诺', 'sortino', '', m.sortino > 1],
                ['卡玛比率', 'calmar', '', m.calmar > 1],
                ['最大回撤', 'max_dd', '%', false],
                ['胜率', 'win_rate', '%', m.win_rate > 50],
                ['盈亏比', 'profit_factor', '', m.profit_factor > 1],
                ['VaR 95%', 'var_95', '%', false],
                ['CVaR 95%', 'cvar_95', '%', false],
            ];
            for (const [label, key, unit, isGood] of metricItems) {
                const val = m[key] !== undefined ? m[key] : '--';
                const cls = typeof val === 'number' ? (isGood ? 'positive' : 'negative') : 'neutral';
                metricsHtml += `<div class="metric-row">
                    <span class="metric-label">${label}</span>
                    <span class="metric-value ${cls}">${typeof val === 'number' ? val.toFixed(2)+unit : val}</span>
                </div>`;
            }
            document.getElementById('metricsTable').innerHTML = metricsHtml;

            // Risk
            const r = state.risk_metrics || {};
            document.getElementById('riskMetrics').innerHTML = `
                <div class="metric-row"><span class="metric-label">VaR 95%</span><span class="metric-value negative">${(r.var_95||0).toFixed(2)}%</span></div>
                <div class="metric-row"><span class="metric-label">CVaR 95%</span><span class="metric-value negative">${(r.cvar_95||0).toFixed(2)}%</span></div>
                <div class="metric-row"><span class="metric-label">GARCH-VaR 95%</span><span class="metric-value negative">${r.garch_var_95 != null ? r.garch_var_95.toFixed(2) + '%' : '--'}</span></div>
                <div class="metric-row"><span class="metric-label">凯利仓位</span><span class="metric-value neutral">${(r.kelly_position||0).toFixed(1)}%</span></div>
                <div class="metric-row"><span class="metric-label">最大历史回撤</span><span class="metric-value negative">${(r.max_drawdown||0).toFixed(2)}%</span></div>
                <div class="metric-row"><span class="metric-label">当前回撤</span><span class="metric-value ${(r.current_drawdown||0) > -5 ? 'positive' : 'negative'}">${(r.current_drawdown||0).toFixed(2)}%</span></div>
                <div class="metric-row"><span class="metric-label">回撤止损线</span><span class="metric-value" style="color:#f85149;">-25%</span></div>
            `;

            // Volatility warning
            const vw = r.vol_warning_level || 'NORMAL';
            const vwBadge = document.getElementById('volWarningBadge');
            vwBadge.textContent = vw;
            if (vw === 'CRITICAL') vwBadge.style.cssText = 'background:rgba(248,81,73,0.2);color:#f85149;border:1px solid #f85149;';
            else if (vw === 'HIGH') vwBadge.style.cssText = 'background:rgba(210,153,29,0.2);color:#d2991d;border:1px solid #d2991d;';
            else if (vw === 'LOW') vwBadge.style.cssText = 'background:rgba(63,185,80,0.2);color:#3fb950;border:1px solid #3fb950;';
            else vwBadge.style.cssText = 'background:rgba(139,148,158,0.2);color:#8b949e;border:1px solid #8b949e;';
            document.getElementById('currentVol').textContent = (r.current_vol||'--') + '%';
            document.getElementById('volPercentile').textContent = r.vol_percentile != null ? 'p' + r.vol_percentile.toFixed(0) : '--';
            document.getElementById('halfLife').textContent = r.half_life != null ? r.half_life.toFixed(1) + 'd' : '--';
            document.getElementById('longRunVol').textContent = (r.long_run_vol||'--') + '%';
            document.getElementById('garchVar').textContent = r.garch_var_95 != null ? r.garch_var_95.toFixed(2) + '%' : '--';
            const f5 = r.forecast_5d || [];
            document.getElementById('forecast5d').textContent = f5.length > 0 ? f5.map(v => v + '%').join(' → ') : '--';

            // Portfolio summary
            const account = state.account || {};
            const positions = state.positions || [];
            let portHtml = '';

            if (account.equity) {
                // Alpaca connected
                const dayPnl = account.day_pnl || 0;
                const pnlCls = dayPnl >= 0 ? 'positive' : 'negative';
                portHtml += `
                    <div class="metric-row"><span class="metric-label">账户权益</span><span class="metric-value">$${(account.equity||0).toLocaleString(undefined,{minimumFractionDigits:2})}</span></div>
                    <div class="metric-row"><span class="metric-label">现金</span><span class="metric-value">$${(account.cash||0).toLocaleString(undefined,{minimumFractionDigits:2})}</span></div>
                    <div class="metric-row"><span class="metric-label">购买力</span><span class="metric-value">$${(account.buying_power||0).toLocaleString(undefined,{minimumFractionDigits:2})}</span></div>
                    <div class="metric-row"><span class="metric-label">日盈亏</span><span class="metric-value ${pnlCls}">$${Number(dayPnl).toFixed(2)} (${(account.day_pnl_pct||0).toFixed(2)}%)</span></div>`;

                if (positions.length > 0) {
                    portHtml += '<table style="margin-top:10px"><tr><th>Symbol</th><th>Qty</th><th>Value</th><th>PnL%</th></tr>';
                    for (const p of positions) {
                        const pCls = (p.pnl_pct || 0) >= 0 ? 'positive' : 'negative';
                        portHtml += `<tr><td>${p.symbol}</td><td>${p.qty}</td><td>$${Number(p.market_value).toFixed(0)}</td><td class="${pCls}">${(p.pnl_pct||0).toFixed(1)}%</td></tr>`;
                    }
                    portHtml += '</table>';
                }
            } else {
                portHtml = '<p style="color:#8b949e;font-size:13px">Paper trading — 连接 Alpaca 以查看实时持仓<br><small>python main.py --mode live --alpaca</small></p>';
            }
            document.getElementById('portfolioSummary').innerHTML = portHtml;

            // Volatility cone
            const cone = state.vol_cone || [];
            if (cone.length > 0) {
                const horizons = cone.map(r => r[0]);
                const cols = ['P5', 'P25', 'P50', 'P75', 'P95'];
                const traces = [];
                // Fill area between P25-P75
                traces.push({
                    x: horizons, y: cone.map(r => r[2]), name: 'P25',
                    type: 'scatter', mode: 'lines', line: { width: 0 },
                    showlegend: false,
                });
                traces.push({
                    x: horizons, y: cone.map(r => r[4]), name: 'P75',
                    type: 'scatter', mode: 'lines', line: { width: 0 },
                    fill: 'tonexty', fillcolor: 'rgba(79,172,254,0.15)',
                    showlegend: false,
                });
                // P50
                traces.push({
                    x: horizons, y: cone.map(r => r[3]), name: 'Median',
                    type: 'scatter', mode: 'lines',
                    line: { color: '#4facfe', width: 2, dash: 'dash' },
                });
                // P5 / P95 (outer bands)
                traces.push({
                    x: horizons, y: cone.map(r => r[1]), name: 'P5',
                    type: 'scatter', mode: 'lines',
                    line: { color: '#f85149', width: 1, dash: 'dot' },
                });
                traces.push({
                    x: horizons, y: cone.map(r => r[5]), name: 'P95',
                    type: 'scatter', mode: 'lines',
                    line: { color: '#f85149', width: 1, dash: 'dot' },
                });
                // Current point
                if (r.current_vol) {
                    traces.push({
                        x: [1], y: [r.current_vol],
                        name: 'Current', mode: 'markers',
                        marker: { color: '#3fb950', size: 10, symbol: 'star' },
                    });
                }
                Plotly.newPlot('volConeChart', traces, {
                    template: 'plotly_dark',
                    margin: { l: 50, r: 20, t: 10, b: 40 },
                    xaxis: { title: 'Horizon (days)', gridcolor: '#21262d' },
                    yaxis: { title: 'Volatility (%)', gridcolor: '#21262d', ticksuffix: '%' },
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                }, { responsive: true, displayModeBar: false });
            }

            // Equity chart
            const eq = state.equity || [];
            if (eq.length > 0) {
                Plotly.newPlot('equityChart', [{
                    x: eq.map(p => p[0]),
                    y: eq.map(p => p[1]),
                    type: 'scatter',
                    mode: 'lines',
                    fill: 'tozeroy',
                    fillcolor: 'rgba(79, 172, 254, 0.1)',
                    line: { color: '#4facfe', width: 2 },
                    name: '权益'
                }], {
                    template: 'plotly_dark',
                    margin: { l: 50, r: 20, t: 10, b: 40 },
                    xaxis: { title: '', gridcolor: '#21262d' },
                    yaxis: { title: 'Equity ($)', gridcolor: '#21262d', tickprefix: '$' },
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                }, { responsive: true, displayModeBar: false });
            }

            // Regime chart
            const rh = state.regime_history || [];
            if (rh.length > 0) {
                const colors = { 0: '#f85149', 1: '#d2991d', 2: '#3fb950' };
                Plotly.newPlot('regimeChart', [{
                    x: rh.map(p => p[0]),
                    y: rh.map(p => p[1]),
                    type: 'scatter',
                    mode: 'lines+markers',
                    marker: { color: rh.map(p => colors[p[1]] || '#666'), size: 4 },
                    line: { color: '#666', width: 1 },
                    name: '市场状态'
                }], {
                    template: 'plotly_dark',
                    margin: { l: 50, r: 20, t: 10, b: 40 },
                    xaxis: { title: '', gridcolor: '#21262d' },
                    yaxis: { title: 'Regime', gridcolor: '#21262d',
                             tickvals: [0, 1, 2],
                             ticktext: ['熊市', '震荡', '牛市'],
                             range: [-0.5, 2.5] },
                    paper_bgcolor: 'rgba(0,0,0,0)',
                    plot_bgcolor: 'rgba(0,0,0,0)',
                }, { responsive: true, displayModeBar: false });
            }
        }

        refresh();
        setInterval(refresh, 30000);
    </script>
</body>
</html>"""


@app.route("/")
def index():
    return render_template_string(INDEX_HTML)


@app.route("/api/state")
def api_state():
    return jsonify(STATE)


@app.route("/api/health")
def api_health():
    """健康检查端点"""
    import psutil
    return jsonify({
        "status": "ok",
        "time": datetime.now().isoformat(),
        "regime": STATE.get("regime_label", "UNKNOWN"),
        "last_update": STATE.get("current_time"),
        "vol_warning": STATE.get("risk_metrics", {}).get("vol_warning_level", "N/A"),
        "memory_pct": psutil.virtual_memory().percent,
        "cpu_pct": psutil.cpu_percent(interval=1),
    })


def update_state(**kwargs):
    """更新全局状态"""
    STATE.update(kwargs)
    STATE["current_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def run_dashboard(host: str = "127.0.0.1", port: int = 8050, debug: bool = False):
    """启动仪表盘"""
    print(f"\n  📊 DeepSeek Quant Dashboard: http://{host}:{port}")
    print(f"  📡 API: http://{host}:{port}/api/state\n")
    app.run(host=host, port=port, debug=debug, use_reloader=False)
