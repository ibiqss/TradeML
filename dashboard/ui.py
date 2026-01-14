"""
Dashboard UI Module

Simple HTML dashboard for the trading bot.
"""

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Trading Bot Dashboard</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: #eee;
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
        }
        
        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 30px;
            padding-bottom: 20px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        
        h1 {
            font-size: 28px;
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .status {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .status-dot {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            background: #00ff88;
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.5; }
        }
        
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .card {
            background: rgba(255,255,255,0.05);
            border-radius: 16px;
            padding: 24px;
            border: 1px solid rgba(255,255,255,0.1);
            backdrop-filter: blur(10px);
        }
        
        .card-title {
            font-size: 14px;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: #888;
            margin-bottom: 12px;
        }
        
        .card-value {
            font-size: 32px;
            font-weight: 700;
        }
        
        .card-value.positive { color: #00ff88; }
        .card-value.negative { color: #ff4757; }
        
        .card-subtitle {
            font-size: 14px;
            color: #888;
            margin-top: 8px;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
            margin-top: 10px;
        }
        
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }
        
        th {
            color: #888;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        .btn {
            background: linear-gradient(90deg, #00d4ff, #7b2ff7);
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            transition: transform 0.2s;
        }
        
        .btn:hover {
            transform: scale(1.05);
        }
        
        .btn-danger {
            background: linear-gradient(90deg, #ff4757, #ff6b81);
        }
        
        #equity-chart {
            width: 100%;
            height: 300px;
            background: rgba(0,0,0,0.2);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #888;
        }
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>🤖 Trading Bot Dashboard</h1>
            <div class="status">
                <span class="status-dot"></span>
                <span id="status-text">Running</span>
            </div>
        </header>
        
        <div class="grid">
            <div class="card">
                <div class="card-title">Portfolio Equity</div>
                <div class="card-value" id="equity">$10,000.00</div>
                <div class="card-subtitle">Initial: $10,000.00</div>
            </div>
            
            <div class="card">
                <div class="card-title">Total Return</div>
                <div class="card-value positive" id="return">+0.00%</div>
                <div class="card-subtitle" id="return-value">$0.00</div>
            </div>
            
            <div class="card">
                <div class="card-title">Max Drawdown</div>
                <div class="card-value negative" id="drawdown">0.00%</div>
                <div class="card-subtitle">From peak</div>
            </div>
            
            <div class="card">
                <div class="card-title">Win Rate</div>
                <div class="card-value" id="winrate">0%</div>
                <div class="card-subtitle" id="trades-count">0 trades</div>
            </div>
        </div>
        
        <div class="card" style="margin-bottom: 30px;">
            <div class="card-title">Equity Curve</div>
            <div id="equity-chart">Loading chart...</div>
        </div>
        
        <div class="grid">
            <div class="card">
                <div class="card-title">Open Positions</div>
                <table id="positions-table">
                    <thead>
                        <tr>
                            <th>Symbol</th>
                            <th>Side</th>
                            <th>Qty</th>
                            <th>PnL</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr><td colspan="4" style="text-align:center;color:#888;">No positions</td></tr>
                    </tbody>
                </table>
            </div>
            
            <div class="card">
                <div class="card-title">Recent Trades</div>
                <table id="trades-table">
                    <thead>
                        <tr>
                            <th>Symbol</th>
                            <th>Side</th>
                            <th>PnL</th>
                            <th>Time</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr><td colspan="4" style="text-align:center;color:#888;">No trades yet</td></tr>
                    </tbody>
                </table>
            </div>
        </div>
        
        <div style="margin-top: 30px; text-align: center;">
            <button class="btn btn-danger" onclick="stopTrading()">Stop Trading</button>
        </div>
    </div>
    
    <script>
        const API_BASE = 'http://localhost:8000';
        
        async function fetchData() {
            try {
                // Fetch portfolio
                const portfolioRes = await fetch(`${API_BASE}/portfolio`);
                if (portfolioRes.ok) {
                    const portfolio = await portfolioRes.json();
                    updatePortfolio(portfolio);
                }
                
                // Fetch positions
                const positionsRes = await fetch(`${API_BASE}/positions`);
                if (positionsRes.ok) {
                    const data = await positionsRes.json();
                    updatePositions(data.positions);
                }
                
                // Fetch trades
                const tradesRes = await fetch(`${API_BASE}/trades?limit=10`);
                if (tradesRes.ok) {
                    const data = await tradesRes.json();
                    updateTrades(data.trades);
                }
            } catch (err) {
                console.error('Failed to fetch data:', err);
            }
        }
        
        function updatePortfolio(p) {
            document.getElementById('equity').textContent = '$' + p.equity.toLocaleString('en-US', {minimumFractionDigits: 2});
            
            const returnEl = document.getElementById('return');
            returnEl.textContent = (p.return_pct >= 0 ? '+' : '') + p.return_pct.toFixed(2) + '%';
            returnEl.className = 'card-value ' + (p.return_pct >= 0 ? 'positive' : 'negative');
            document.getElementById('return-value').textContent = '$' + p.total_pnl.toFixed(2);
            
            document.getElementById('drawdown').textContent = p.drawdown.toFixed(2) + '%';
        }
        
        function updatePositions(positions) {
            const tbody = document.querySelector('#positions-table tbody');
            if (positions.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:#888;">No positions</td></tr>';
                return;
            }
            
            tbody.innerHTML = positions.map(p => `
                <tr>
                    <td>${p.symbol}</td>
                    <td>${p.side}</td>
                    <td>${p.quantity.toFixed(4)}</td>
                    <td class="${p.unrealized_pnl >= 0 ? 'positive' : 'negative'}">
                        $${p.unrealized_pnl.toFixed(2)}
                    </td>
                </tr>
            `).join('');
        }
        
        function updateTrades(trades) {
            const tbody = document.querySelector('#trades-table tbody');
            if (trades.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:#888;">No trades yet</td></tr>';
                return;
            }
            
            tbody.innerHTML = trades.slice(0, 5).map(t => `
                <tr>
                    <td>${t.symbol}</td>
                    <td>${t.side}</td>
                    <td class="${t.pnl >= 0 ? 'positive' : 'negative'}">
                        $${t.pnl.toFixed(2)}
                    </td>
                    <td>${new Date(t.exit_time).toLocaleTimeString()}</td>
                </tr>
            `).join('');
            
            // Update win rate
            const wins = trades.filter(t => t.pnl > 0).length;
            const winRate = trades.length > 0 ? (wins / trades.length * 100).toFixed(1) : 0;
            document.getElementById('winrate').textContent = winRate + '%';
            document.getElementById('trades-count').textContent = trades.length + ' trades';
        }
        
        async function stopTrading() {
            if (confirm('Are you sure you want to stop trading?')) {
                await fetch(`${API_BASE}/stop`, { method: 'POST' });
                document.getElementById('status-text').textContent = 'Stopped';
                document.querySelector('.status-dot').style.background = '#ff4757';
            }
        }
        
        // Fetch data every 5 seconds
        fetchData();
        setInterval(fetchData, 5000);
    </script>
</body>
</html>
"""


def get_dashboard_html() -> str:
    """Get the dashboard HTML template."""
    return HTML_TEMPLATE


def serve_dashboard(host: str = "127.0.0.1", port: int = 8080) -> None:
    """
    Serve the dashboard as a simple HTML page.
    
    Args:
        host: Host to bind to
        port: Port to listen on
    """
    from http.server import HTTPServer, SimpleHTTPRequestHandler
    import tempfile
    import os
    
    # Create temp directory with HTML file
    with tempfile.TemporaryDirectory() as tmpdir:
        html_path = os.path.join(tmpdir, "index.html")
        with open(html_path, "w") as f:
            f.write(HTML_TEMPLATE)
        
        os.chdir(tmpdir)
        
        print(f"Dashboard running at http://{host}:{port}")
        httpd = HTTPServer((host, port), SimpleHTTPRequestHandler)
        httpd.serve_forever()
