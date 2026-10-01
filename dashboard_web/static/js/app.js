(function () {
  const root = document.querySelector('[data-shadow-dashboard]');
  if (!root) return;

  const $ = (selector) => root.querySelector(selector);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
  const shortTime = (value) => {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return esc(value);
    return date.toLocaleString('tr-TR', { day:'2-digit', month:'2-digit', hour:'2-digit', minute:'2-digit' });
  };
  const relative = (value) => {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return esc(value);
    const seconds = Math.max(0, Math.round((Date.now() - date.getTime()) / 1000));
    if (seconds < 60) return `${seconds}s önce`;
    if (seconds < 3600) return `${Math.round(seconds / 60)}dk önce`;
    return `${Math.round(seconds / 3600)}sa önce`;
  };

  function setText(selector, value) { const node = $(selector); if (node) node.textContent = value; }

  function renderSleeves(sleeves) {
    const node = $('[data-sleeves]');
    node.innerHTML = sleeves.map((sleeve) => {
      const key = sleeve.name.toLowerCase().replace(/[^a-z0-9]+/g, '-');
      const positive = Number(sleeve.positive || 0);
      const state = positive ? 'POSITIVE' : 'WATCHING';
      const accent = positive ? 'positive' : 'quiet';
      return `<article class="sleeve-card ${accent}">
        <div class="sleeve-top"><span class="sleeve-marker ${accent}"></span><span class="sleeve-name">${esc(sleeve.name)}</span><span class="sleeve-state ${accent}">${state}</span></div>
        <div class="sleeve-number">${positive}<small> pozitif</small></div>
        <div class="sleeve-stats"><span>${Number(sleeve.checks || 0)} check</span><span>${Number(sleeve.queued || 0)} queued</span><span>${Number(sleeve.ignored || 0)} ignored</span></div>
        <div class="sleeve-foot">${sleeve.last_signal ? `${esc(sleeve.last_signal.symbol)} · ${esc(sleeve.last_signal.side)} · ${shortTime(sleeve.last_signal.candle_time)}` : esc(sleeve.last_reason || 'Henüz pozitif karar yok')}</div>
      </article>`;
    }).join('');
  }

  function healthLabel(data) {
    const statuses = Object.values(data || {});
    if (!statuses.length) return { text: 'Bekliyor', cls: 'warn' };
    const ready = statuses.filter((value) => value && value.ws_recent && value.raw_klines_ok).length;
    if (ready === statuses.length) return { text: 'Sağlıklı', cls: 'good' };
    if (ready > 0) return { text: 'Kısmi', cls: 'warn' };
    return { text: 'Kontrol', cls: 'bad' };
  }

  function renderRuntimes(runtimes) {
    const node = $('[data-runtimes]');
    node.innerHTML = Object.values(runtimes).map((runtime) => {
      const live = runtime.health && runtime.health.ok;
      const health = healthLabel(runtime.data_status);
      const symbols = Object.entries(runtime.data_status || {});
      return `<div class="runtime-row">
        <div class="runtime-title"><span class="timeframe-badge">${esc(runtime.timeframe.toUpperCase())}</span><strong>${live ? 'Process çalışıyor' : 'Process görünmüyor'}</strong><span class="runtime-age">${relative(runtime.last_event)}</span></div>
        <div class="runtime-meta"><span><i class="status-dot ${live ? 'good' : 'bad'}"></i> HTTP ${live ? '200' : 'offline'}</span><span><i class="status-dot ${health.cls}"></i> ${health.text}</span><span>${runtime.checks || 0} decision</span><span>${runtime.events || 0} toplam event</span></div>
        <div class="symbol-health">${symbols.map(([symbol, status]) => `<span class="symbol-chip"><b>${esc(symbol.replace('/USDT',''))}</b><i class="status-dot ${status.ws_recent ? 'good' : 'bad'}"></i> WS <i class="status-dot ${status.raw_klines_ok ? 'good' : 'bad'}"></i> DATA</span>`).join('')}</div>
      </div>`;
    }).join('');
  }

  function renderPaper(runtimes) {
    const node = $('[data-paper-state]');
    const rows = [];
    Object.values(runtimes).forEach((runtime) => {
      const state = runtime.state || {};
      const performance = runtime.paper_performance || {};
      if (state.pending) rows.push(`<div class="paper-item pending"><span class="paper-badge">PENDING</span><div><strong>${esc(state.pending.symbol)} · ${esc(state.pending.side)}</strong><small>${esc(state.pending.component || '')}</small></div><time>${shortTime(state.pending.signal_time)}</time></div>`);
      if (state.open) {
        const openPnl = performance.unrealized_pnl_pct == null ? 'mark bekleniyor' : `${Number(performance.unrealized_pnl_pct) >= 0 ? '+' : ''}${Number(performance.unrealized_pnl_pct).toFixed(2)}% · ${Number(performance.unrealized_pnl_usdt).toFixed(2)} USDT`;
        const mark = performance.mark_price == null ? '' : ` · mark ${Number(performance.mark_price).toFixed(2)}`;
        rows.push(`<div class="paper-item open"><span class="paper-badge">OPEN</span><div><strong>${esc(state.open.symbol)} · ${esc(state.open.side)}</strong><small>entry ${esc(state.open.entry_price)}${mark} · açık PnL ${esc(openPnl)}</small></div><time>${shortTime(state.open.entry_time)}</time></div>`);
      }
      const trades = state.trades || [];
      if (trades.length) {
        const trade = trades[trades.length - 1];
        const tradePnl = trade.pnl_pct == null ? '—' : `${Number(trade.pnl_pct) >= 0 ? '+' : ''}${Number(trade.pnl_pct).toFixed(2)}% · ${Number(trade.pnl_usdt || 0).toFixed(2)} USDT`;
        rows.push(`<div class="paper-item closed"><span class="paper-badge">CLOSED</span><div><strong>${esc(trade.symbol)} · ${esc(trade.side)}</strong><small>${esc(trade.exit_reason || 'exit')} · PnL ${esc(tradePnl)}</small></div><time>${shortTime(trade.exit_time)}</time></div>`);
      }
    });
    node.innerHTML = rows.length ? rows.join('') : '<div class="empty-state"><i class="ph ph-hourglass-low"></i><span>Bekleyen veya açık paper pozisyon yok.</span></div>';
  }

  function renderPositive(rows) {
    const node = $('[data-positive-signals]');
    node.innerHTML = rows.length ? `<table class="signal-table"><thead><tr><th>Sleeve</th><th>Coin</th><th>Yön</th><th>Güven</th><th>Aday</th><th>Mum</th><th>TF</th></tr></thead><tbody>${rows.slice(0, 20).map((row) => `<tr title="${esc(row.reason || '')}"><td><span class="table-sleeve">${esc(row.sleeve)}</span></td><td>${esc(row.symbol)}</td><td><span class="side ${String(row.side).toLowerCase()}">${esc(row.side)}</span></td><td>${row.confidence == null ? '—' : `${(Number(row.confidence) * 100).toFixed(0)}%`}</td><td><span class="candidate-cell">${esc(row.variant || row.candidate_id || '—')}</span></td><td>${shortTime(row.candle_time)}</td><td>${esc(row.timeframe.toUpperCase())}</td></tr>`).join('')}</tbody></table>` : '<div class="empty-state"><i class="ph ph-target"></i><span>Henüz benzersiz pozitif shadow sinyali yok.</span></div>';
  }

  function eventLabel(event) {
    const labels = {
      signal_decision: 'Karar',
      research_paper_runtime_heartbeat: 'Heartbeat',
      research_paper_signal_queued: 'Paper queue',
      research_paper_signal_ignored: 'Ignored',
      research_paper_entry: 'Paper entry',
      research_paper_exit: 'Paper exit',
      research_paper_recovery: 'Recovery replay',
      research_paper_recovery_error: 'Recovery error',
    };
    return labels[event.event_type] || event.event_type || 'event';
  }

  function renderEvents(events) {
    const filter = $('[data-event-filter]').value;
    const filtered = filter === 'all' ? events : events.filter((event) => event.event_type === filter);
    const node = $('[data-events]');
    node.innerHTML = filtered.slice(0, 35).map((event) => {
      const recovery = event.event_type === 'research_paper_recovery' ? `replay ${Number(event.bars_replayed || 0)} bar${event.history_gap ? ' · window gap' : ''}` : '';
      return `<div class="event-row" title="${esc(event.reason || '')}"><span class="event-time">${shortTime(event.ts)}</span><span class="event-label ${event.event_type === 'research_paper_signal_queued' ? 'accent' : ''}">${esc(eventLabel(event))}</span><span class="event-detail">${esc(event.symbol || '')}${event.shadow_signal ? ` · ${esc(event.shadow_signal)}` : ''}${event.decision_state ? ` · ${esc(event.decision_state)}` : ''}${event.reason ? ` · ${esc(event.reason)}` : ''}${recovery ? ` · ${esc(recovery)}` : ''}</span><span class="event-tf">${esc((event.timeframe || '').toUpperCase())}</span></div>`;
    }).join('') || '<div class="empty-state"><i class="ph ph-list-dashes"></i><span>Bu filtrede event yok.</span></div>';
  }

  function renderActivity(rows) {
    const node = $('[data-shadow-activity]');
    if (!node) return;
    if (!rows.length) {
      node.innerHTML = '<div class="empty-state"><i class="ph ph-chart-bar"></i><span>Shadow activity verisi yok.</span></div>';
      return;
    }
    const max = Math.max(...rows.map((row) => Number(row.checks || 0) + Number(row.heartbeat || 0) + Number(row.queued || 0) + Number(row.ignored || 0)), 1);
    node.innerHTML = `<div class="activity-bars">${rows.map((row) => {
      const checks = Number(row.checks || 0);
      const heartbeat = Number(row.heartbeat || 0);
      const queued = Number(row.queued || 0);
      const ignored = Number(row.ignored || 0);
      const height = Math.max(3, Math.round(((checks + heartbeat + queued + ignored) / max) * 100));
      return `<div class="activity-column" data-tooltip="${esc(row.label)} · ${checks} karar · ${heartbeat} heartbeat · ${queued} queue"><div class="activity-value">${checks || ''}</div><div class="activity-bar-track"><span class="activity-bar-fill" style="height:${height}%"></span><span class="activity-bar-mark positive" style="height:${Math.max(0, Math.round((Number(row.positive || 0) / Math.max(checks, 1)) * 100))}%"></span></div><span class="activity-label">${esc(row.label)}</span></div>`;
    }).join('')}</div><div class="activity-legend"><span><i class="legend-dot cyan"></i>decision</span><span><i class="legend-dot green"></i>positive</span><span><i class="legend-dot muted"></i>heartbeat</span></div>`;
  }

  function renderSleeveMix(sleeves) {
    const node = $('[data-sleeve-mix]');
    if (!node) return;
    const max = Math.max(...sleeves.map((sleeve) => Number(sleeve.checks || 0)), 1);
    node.innerHTML = sleeves.map((sleeve) => {
      const checks = Number(sleeve.checks || 0);
      const positive = Number(sleeve.positive || 0);
      return `<div class="mix-row"><div class="mix-label"><span>${esc(sleeve.name)}</span><strong>${checks} / ${positive}</strong></div><div class="mix-track"><span class="mix-fill" style="width:${Math.round((checks / max) * 100)}%"></span><span class="mix-positive" style="width:${Math.round((positive / Math.max(checks, 1)) * 100)}%"></span></div></div>`;
    }).join('');
  }

  function renderParity(data) {
    const node = $('[data-shadow-parity]');
    if (!node) return;
    const parity = data.performance?.parity || {};
    const status = parity.status || 'NO_TRADES';
    const label = {
      EXACT_MATCH: 'Exact backtest eşleşmesi',
      DISTRIBUTION_ONLY: 'Tarihsel dağılım referansı',
      MISSING_REFERENCE: 'Backtest referansı eksik',
      NO_TRADES: 'Henüz karşılaştırma yok',
    }[status] || status;
    setText('[data-shadow-parity-status]', label);
    const rows = [
      ['Exact match', parity.exact_matches ?? 0],
      ['Distribution-only', parity.distribution_only ?? 0],
      ['Missing reference', parity.missing_reference ?? 0],
      ['Closed comparisons', parity.closed_comparisons ?? 0],
      ['Avg PnL delta', parity.avg_pnl_delta_bps == null ? '—' : `${Number(parity.avg_pnl_delta_bps).toFixed(1)} bps`],
    ];
    const runtimeRows = Object.values(data.runtimes || {}).map((runtime) => {
      const ref = runtime.paper_performance?.parity || {};
      const historical = ref.historical || {};
      const median = historical.net_return_bps?.median;
      const winRate = historical.win_rate;
      const detail = ref.status === 'DISTRIBUTION_ONLY'
        ? `${Number(ref.reference_match_count || 0)} historical rows · median ${median == null ? '—' : `${Number(median).toFixed(1)} bps`} · win ${(Number(winRate || 0) * 100).toFixed(1)}%`
        : `${ref.status || 'NO_TRADES'} · ${Number(ref.closed_comparisons || 0)} closed`;
      return `<div class="parity-runtime-row"><span>${esc(runtime.timeframe.toUpperCase())}</span><strong>${esc(ref.variant || '—')}</strong><small>${esc(detail)}</small></div>`;
    }).join('');
    node.innerHTML = rows.map(([key, value]) => `<div><span>${esc(key)}</span><strong>${esc(value)}</strong></div>`).join('') + runtimeRows;
  }

  function render(data, envelope) {
    setText('[data-total-checks]', data.totals.checks);
    setText('[data-positive-count]', data.totals.positive_unique);
    setText('[data-queued]', data.totals.queued);
    setText('[data-ignored]', data.totals.ignored);
    setText('[data-paper-trades]', data.totals.paper_trades);
    const performance = data.performance || {};
    const money = (value) => value == null ? '—' : `${Number(value).toFixed(2)} USDT`;
    const pct = (value) => value == null ? '—' : `${Number(value) >= 0 ? '+' : ''}${Number(value).toFixed(2)}%`;
    setText('[data-shadow-realized-pnl]', `${pct(performance.realized_pnl_pct)} · ${money(performance.realized_pnl_usdt)}`);
    setText('[data-shadow-unrealized-pnl]', `${pct(performance.unrealized_pnl_pct)} · ${money(performance.unrealized_pnl_usdt)}`);
    setText('[data-shadow-total-pnl]', `${pct(performance.total_pnl_pct)} · ${money(performance.total_pnl_usdt)}`);
    setText('[data-shadow-equity-card]', money(performance.equity_usdt));
    setText('[data-shadow-equity]', `${money(performance.equity_usdt)} · ${Number(performance.wallet_count || 0)} wallet`);
    setText('[data-shadow-closed-trades]', performance.closed_trades ?? 0);
    setText('[data-shadow-wins]', performance.wins ?? 0);
    setText('[data-shadow-losses]', performance.losses ?? 0);
    setText('[data-shadow-open-positions]', performance.open_positions ?? 0);
    setText('[data-shadow-mark-status]', performance.mark_status === 'MARKED' ? `Mark ${shortTime(performance.mark_time)} · ${money(performance.mark_price)}` : 'Mark bekleniyor');
    setText('[data-last-updated]', `Son okuma ${shortTime(data.generated_at)}`);
    setText('[data-api-status]', `API OK · ${envelope?.freshness?.status || 'unknown'} · ${shortTime(data.generated_at)}`);
    renderSleeves(data.sleeves || []);
    renderRuntimes(data.runtimes || {});
    renderPaper(data.runtimes || {});
    renderParity(data);
    renderPositive(data.positive_signals || []);
    renderEvents(data.events || []);
    renderActivity(data.activity || []);
    renderSleeveMix(data.sleeves || []);
  }

  async function refresh() {
    const button = $('[data-refresh]');
    button.classList.add('is-loading');
    try {
      const response = await fetch('/api/shadow/summary', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      render(payload.data || payload, payload);
    } catch (error) {
      setText('[data-api-status]', `API hata: ${error.message}`);
    } finally {
      button.classList.remove('is-loading');
    }
  }

  $('[data-refresh]').addEventListener('click', refresh);
  $('[data-event-filter]').addEventListener('change', () => refresh());
  refresh();
  window.setInterval(refresh, 8000);
})();

(function () {
  const root = document.querySelector('[data-research-dashboard]');
  if (!root) return;
  const $ = (selector) => root.querySelector(selector);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
  const shortTime = (value) => { if (!value) return '—'; const date = new Date(value); return Number.isNaN(date.getTime()) ? esc(value) : date.toLocaleString('tr-TR',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'}); };
  const num = (value, digits = 2) => value == null || Number.isNaN(Number(value)) ? '—' : Number(value).toFixed(digits);
  const setText = (selector, value) => { const node = $(selector); if (node) node.textContent = value; };
  let latestItems = [];
  function statusClass(status) { return String(status || '').includes('CAVEAT') ? 'warn' : status === 'SHADOW_READY' ? 'good' : 'bad'; }
  function renderStatus(items) {
    const counts = items.reduce((acc, item) => { const key = item.status || 'UNKNOWN'; acc[key] = (acc[key] || 0) + 1; return acc; }, {});
    const rows = [['SHADOW_OBSERVATION_ALLOWED','Observation allowed','good'],['NON_COMPARABLE','Non-comparable','bad'],['SHADOW_READY','Legacy shadow ready','warn'],['SHADOW_READY_WITH_RESEARCH_CAVEAT','Legacy caveat','warn'],['BLOCKED','Blocked','bad']];
    $('[data-research-status]').innerHTML = rows.map(([key,label,cls]) => `<div class="mix-row"><div class="mix-label"><span>${label}</span><strong>${counts[key] || 0}</strong></div><div class="mix-track"><span class="mix-fill ${cls}" style="width:${items.length ? Math.round(((counts[key] || 0) / items.length) * 100) : 0}%"></span></div></div>`).join('');
  }
  function renderTable(items) {
    const node = $('[data-research-candidates]');
    node.innerHTML = items.length ? `<table class="research-table"><thead><tr><th>Aday</th><th>Sleeve</th><th>Yön</th><th>TF</th><th>Status</th><th>Kanıt</th><th></th></tr></thead><tbody>${items.map((item) => `<tr><td><strong>${esc(item.candidate_id)}</strong><small>${esc(item.component)}</small></td><td>${esc(item.sleeve)}</td><td><span class="side ${String(item.side || '').toLowerCase()}">${esc(item.side)}</span></td><td>${esc(item.timeframe)}</td><td><span class="research-status ${statusClass(item.status)}">${esc(item.status)}</span></td><td>${Number(item.evidence_count || 0)}</td><td><a class="table-link" href="/research/candidates/${encodeURIComponent(item.candidate_id)}">Detay <i class="ph-bold ph-arrow-up-right"></i></a></td></tr>`).join('')}</tbody></table>` : '<div class="empty-state"><i class="ph ph-magnifying-glass"></i><span>Bu filtrede aday bulunamadı.</span></div>';
  }
  function render(items, meta, envelope) {
    latestItems = items;
    setText('[data-research-count]', items.length);
    setText('[data-research-ready]', items.filter((item) => item.status === 'SHADOW_READY').length);
    setText('[data-research-caveat]', items.filter((item) => String(item.status || '').includes('CAVEAT')).length);
    setText('[data-research-evidence]', items.reduce((sum, item) => sum + Number(item.evidence_count || 0), 0));
    setText('[data-research-source]', `${meta?.count || items.length} registry candidate`);
    setText('[data-research-updated]', `Son okuma ${shortTime(new Date().toISOString())}`);
    setText('[data-research-api-status]', `API OK · ${envelope?.freshness?.status || 'unknown'}`);
    renderTable(items); renderStatus(items);
  }
  async function refresh() {
    const params = new URLSearchParams();
    root.querySelectorAll('[data-research-filter]').forEach((field) => { if (field.value) params.set(field.dataset.researchFilter, field.value); });
    const button = $('[data-research-refresh]'); button.classList.add('is-loading');
    try { const response = await fetch(`/api/research/candidates?${params.toString()}`, {cache:'no-store'}); if (!response.ok) throw new Error(`HTTP ${response.status}`); const payload = await response.json(); const data = payload.data || payload; render(data.items || [], data, payload); }
    catch (error) { setText('[data-research-api-status]', `API hata: ${error.message}`); }
    finally { button.classList.remove('is-loading'); }
  }
  $('[data-research-refresh]').addEventListener('click', refresh);
  root.querySelectorAll('[data-research-filter]').forEach((field) => field.addEventListener('input', refresh));
  refresh(); window.setInterval(refresh, 15000);
})();

(function () {
  const root = document.querySelector('[data-candidate-dashboard]');
  if (!root) return;
  const id = root.dataset.candidateId;
  const $ = (selector) => root.querySelector(selector);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
  const num = (value, digits = 2) => value == null || Number.isNaN(Number(value)) ? '—' : Number(value).toFixed(digits);
  const shortTime = (value) => { if (!value) return '—'; const date = new Date(value); return Number.isNaN(date.getTime()) ? esc(value) : date.toLocaleString('tr-TR',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'}); };
  const setText = (selector, value) => { const node = $(selector); if (node) node.textContent = value; };
  function drawCandidateVisuals(visuals) {
    const equityNode = root.querySelector('[data-candidate-equity]');
    const equity = visuals?.equity || [];
    const dd = visuals?.drawdown || [];
    if (!equityNode || !equity.length) {
      if (equityNode) equityNode.innerHTML = '<div class="empty-state"><i class="ph ph-chart-line"></i><span>Trade ledger içinde çizilebilir equity verisi yok.</span></div>';
    } else {
      const width = 720; const height = 190; const pad = 18;
      const values = equity.map((row) => Number(row.value)); const min = Math.min(...values); const max = Math.max(...values); const span = Math.max(max - min, 0.0001);
      const points = equity.map((row, index) => `${pad + index * ((width - pad * 2) / Math.max(equity.length - 1, 1))},${height - pad - ((Number(row.value) - min) / span) * (height - pad * 2)}`).join(' ');
      const ddValues = dd.map((row) => Number(row.value)); const ddMin = Math.min(...ddValues, 0); const ddMax = Math.max(...ddValues, 0); const ddSpan = Math.max(ddMax - ddMin, 0.0001);
      const ddPoints = dd.map((row, index) => `${pad + index * ((width - pad * 2) / Math.max(dd.length - 1, 1))},${height - pad - ((Number(row.value) - ddMin) / ddSpan) * (height - pad * 2)}`).join(' ');
      equityNode.innerHTML = `<svg class="candidate-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="Equity line and drawdown line"><title>Equity and drawdown</title><line class="chart-baseline" x1="${pad}" x2="${width-pad}" y1="${height-pad}" y2="${height-pad}"/><polyline class="candidate-equity-line" points="${points}"/><polyline class="candidate-dd-line" points="${ddPoints}"/><text x="${pad}" y="14">${num(max,2)}</text><text x="${pad}" y="${height-2}">${num(min,2)}</text></svg><div class="chart-legend"><span><i class="legend-dot cyan"></i>equity</span><span><i class="legend-dot red"></i>drawdown</span><span>${equity.length} trade</span></div>`;
    }
    const periodNode = root.querySelector('[data-candidate-periods]'); const periods = visuals?.periods || [];
    if (periodNode) periodNode.innerHTML = periods.length ? periods.map((row) => `<div class="period-row"><div><span>${esc(row.period)}</span><strong class="${Number(row.return_pct) >= 0 ? 'positive-text' : 'negative-text'}">${num(row.return_pct,2)}%</strong></div><div class="period-track"><span class="period-fill ${Number(row.return_pct) >= 0 ? 'positive' : 'negative'}" style="width:${Math.min(100,Math.max(4,Math.abs(Number(row.return_pct))))}%"></span></div></div>`).join('') : '<div class="empty-state"><i class="ph ph-chart-bar"></i><span>Dönemsel return verisi yok.</span></div>';
  }
  function pickMetrics(metrics) {
    const preferred = metrics.filter((row) => /canonical_research\.(180d|last120|last54)/.test(row.scope));
    return (preferred.length ? preferred : metrics).slice(0, 12);
  }
  function metricValue(value) { if (Array.isArray(value)) return `${value.length} kayıt`; if (typeof value === 'number') return num(value, Math.abs(value) >= 100 ? 1 : 2); return String(value ?? '—'); }
  function renderControls(gates, metrics) {
    const node = root.querySelector('[data-candidate-controls]');
    if (!node) return;
    const relevantGates = gates.filter((gate) => /shift|random|monte|walk|stress|cost|parity|holdout|recent|lifecycle|replay/i.test(`${gate.name} ${gate.scope}`));
    const relevantMetrics = metrics.flatMap((row) => Object.entries(row.metrics || {}).filter(([key]) => /shift|random|monte|walk|stress|cost|holdout|recent|drawdown|profit_factor/i.test(key)).map(([key, value]) => ({key, value, scope: row.scope})));
    const gateMarkup = relevantGates.map((gate) => `<div class="control-row ${String(gate.status).toLowerCase()}"><span><i class="status-dot ${gate.status === 'PASS' ? 'good' : 'bad'}"></i>${esc(gate.name)}</span><strong>${esc(gate.status)}</strong><small>${esc(gate.scope)}</small></div>`).join('');
    const metricMarkup = relevantMetrics.slice(0, 18).map((row) => `<div class="control-metric"><span>${esc(row.key)}</span><strong>${esc(metricValue(row.value))}</strong><small>${esc(row.scope)}</small></div>`).join('');
    node.innerHTML = gateMarkup + metricMarkup || '<div class="empty-state">Shifted, random veya stress sonucu raporlanmamış.</div>';
  }
  function renderEngines(visuals) {
    const node = root.querySelector('[data-candidate-engines]');
    if (!node) return;
    const items = visuals?.engine_comparison || [];
    node.innerHTML = items.length ? items.map((item) => {
      const metrics = item.metrics || {};
      const name = String(item.engine || '').split('.').filter(Boolean).slice(-1)[0] || 'engine';
      const pnl = metrics.total_pnl_bps != null ? `${num(metrics.total_pnl_bps, 1)} bps` : metrics.total_pnl_pct != null ? `${num(metrics.total_pnl_pct, 2)}%` : '—';
      return `<div class="engine-row"><span class="engine-name">${esc(name)}</span><strong>${pnl}</strong><span>PF ${num(metrics.profit_factor, 2)}</span><small>${metrics.trades != null ? `${esc(metrics.trades)} trade` : esc(metrics.status || 'rapor')}</small></div>`;
    }).join('') : '<div class="empty-state">Bağımsız engine sonucu bulunamadı.</div>';
  }
  function render(data) {
    const candidate = data.candidate || {}; const gates = data.gates || []; const metrics = pickMetrics(data.metrics || []); const evidence = data.evidence || [];
    setText('[data-candidate-title]', candidate.candidate_id || 'Aday bulunamadı');
    setText('[data-candidate-subtitle]', `${candidate.component || '—'} · ${candidate.side || '—'} · ${candidate.timeframe || '—'}`);
    setText('[data-candidate-status]', candidate.status || '—'); setText('[data-candidate-sleeve]', candidate.sleeve || '—');
    const numericRows = metrics.flatMap((row) => Object.entries(row.metrics || {}).map(([key,value]) => ({key,value,scope:row.scope})));
    const pnl = numericRows.find((row) => /total_pnl|capital_return|pnl_pct/.test(row.key)); const pf = numericRows.find((row) => row.key === 'profit_factor');
    setText('[data-candidate-pnl]', pnl ? `${num(pnl.value, 2)}${/bps/.test(pnl.key) ? ' bps' : '%'}` : '—'); setText('[data-candidate-pf]', `PF ${pf ? num(pf.value, 2) : '—'}`);
    const passed = gates.filter((gate) => gate.status === 'PASS').length; setText('[data-candidate-gate-count]', `${passed}/${gates.length}`); setText('[data-candidate-evidence-count]', evidence.length); setText('[data-candidate-updated]', `Okuma ${shortTime(new Date().toISOString())}`); setText('[data-candidate-source]', `${evidence.length} evidence · ${candidate.evidence_bundle || 'registry'}`); setText('[data-candidate-api-status]', 'API OK');
    $('[data-candidate-gate-count]').closest('.metric-card')?.classList.toggle('metric-card-warning', gates.some((gate) => gate.status === 'FAIL'));
    $('[data-candidate-gate-count]').parentElement.querySelector('.metric-hint').textContent = gates.some((gate) => gate.status === 'FAIL') ? 'en az bir gate başarısız' : 'raporlanan kontroller';
    root.querySelector('[data-candidate-gates]').innerHTML = gates.length ? gates.slice(0, 28).map((gate) => `<div class="gate-row ${String(gate.status).toLowerCase()}"><span><i class="status-dot ${gate.status === 'PASS' ? 'good' : 'bad'}"></i>${esc(gate.name)}</span><strong>${esc(gate.status)}</strong><small>${esc(gate.scope)}</small></div>`).join('') : '<div class="empty-state">Gate verisi yok.</div>';
    root.querySelector('[data-candidate-metrics]').innerHTML = metrics.length ? metrics.map((row) => `<div class="metric-window"><div class="metric-window-title"><strong>${esc(row.scope)}</strong><span>${esc(row.symbol || '')}</span></div><div class="metric-window-grid">${Object.entries(row.metrics || {}).slice(0, 8).map(([key,value]) => `<span><small>${esc(key)}</small><b>${esc(metricValue(value))}</b></span>`).join('')}</div></div>`).join('') : '<div class="empty-state">Metrik verisi yok.</div>';
    root.querySelector('[data-candidate-evidence]').innerHTML = evidence.length ? evidence.map((item) => `<a class="evidence-item" href="/api/research/artifact?path=${encodeURIComponent(item.path)}" target="_blank" rel="noreferrer"><i class="ph ph-file-text"></i><div><strong>${esc(item.path)}</strong><small>${esc(item.relation)} · ${esc(item.schema_version || 'untyped')}</small></div><span>${Number(item.size || 0).toLocaleString('tr-TR')} B</span></a>`).join('') : '<div class="empty-state">Evidence bulunamadı.</div>';
    const notes = [candidate.research_caveat, candidate.blocking_issue, candidate.component && `Component: ${candidate.component}`, candidate.paper_component && `Paper component: ${candidate.paper_component}`].filter(Boolean);
    root.querySelector('[data-candidate-notes]').innerHTML = notes.length ? notes.map((note) => `<div class="note-row"><i class="ph ph-info"></i><span>${esc(note)}</span></div>`).join('') : '<div class="note-row good-note"><i class="ph ph-check-circle"></i><span>Registry’de ek caveat bulunmuyor.</span></div>';
    renderControls(gates, data.metrics || []); renderEngines(data.visuals || {});
    drawCandidateVisuals(data.visuals || {});
  }
  async function refresh() { try { const response = await fetch(`/api/research/candidates/${encodeURIComponent(id)}`, {cache:'no-store'}); if (!response.ok) throw new Error(`HTTP ${response.status}`); const payload = await response.json(); render(payload.data || payload); setText('[data-candidate-api-status]', `API OK · ${payload.freshness?.status || 'unknown'}`); } catch (error) { setText('[data-candidate-api-status]', `API hata: ${error.message}`); } }
  refresh(); window.setInterval(refresh, 20000);
})();

(function () {
  const root = document.querySelector('[data-audit-dashboard]');
  if (!root) return;
  const $ = (selector) => root.querySelector(selector);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
  const shortTime = (value) => { if (!value) return '—'; const date = new Date(value); return Number.isNaN(date.getTime()) ? esc(value) : date.toLocaleString('tr-TR',{day:'2-digit',month:'2-digit',hour:'2-digit',minute:'2-digit'}); };
  const setText = (selector, value) => { const node = $(selector); if (node) node.textContent = value; };
  function renderHealth(payload) {
    const data = payload.data || payload; const artifacts = data.artifacts || []; const runtimeFiles = data.runtime_files || []; const warnings = payload.warnings || data.missing || [];
    setText('[data-audit-readable]', artifacts.filter((item) => item.readable).length + runtimeFiles.filter((item) => item.readable).length); setText('[data-audit-warnings]', warnings.length); setText('[data-audit-index]', data.index_db ? 'READY' : '—');
    const dot = $('[data-audit-health-status]'); dot.className = `status-dot ${warnings.length ? 'warn' : 'good'}`;
    const rows = [...artifacts.map((item) => ({...item, kind: 'report'})), ...runtimeFiles.map((item) => ({...item, kind: 'runtime'}))];
    $('[data-audit-artifacts]').innerHTML = rows.slice(0, 70).map((item) => `<div class="artifact-row"><span><i class="status-dot ${item.readable ? 'good' : 'bad'}"></i>${esc(item.path)}</span><small>${esc(item.kind)} · ${esc(item.schema_version || 'json')} · ${Number(item.size || 0).toLocaleString('tr-TR')} B</small></div>`).join('') || '<div class="empty-state">Artifact yok.</div>';
  }
  function renderEvents(payload) {
    const data = payload.data || payload; const events = data.items || [];
    setText('[data-audit-events-count]', data.count || events.length); $('[data-audit-events]').innerHTML = events.map((event) => `<div class="event-row"><span class="event-time">${shortTime(event.ts)}</span><span class="event-label">${esc(event.event_type)}</span><span class="event-detail">${esc(event.runtime)} · ${esc(event.symbol || '')}${event.side ? ` · ${esc(event.side)}` : ''}${event.reason ? ` · ${esc(event.reason)}` : ''}</span><span class="event-tf">${esc(event.decision_state || '')}</span></div>`).join('') || '<div class="empty-state">Event yok.</div>';
  }
  async function refresh() {
    const params = new URLSearchParams(); if ($('[data-audit-runtime]').value) params.set('runtime',$('[data-audit-runtime]').value); if ($('[data-audit-type]').value) params.set('event_type',$('[data-audit-type]').value); params.set('limit','120');
    try { const [healthResponse, eventResponse] = await Promise.all([fetch('/api/data-health',{cache:'no-store'}),fetch(`/api/audit/events?${params.toString()}`,{cache:'no-store'})]); if (!healthResponse.ok || !eventResponse.ok) throw new Error('API response error'); const health=await healthResponse.json(); const events=await eventResponse.json(); renderHealth(health); renderEvents(events); setText('[data-audit-updated]', `Son okuma ${shortTime(new Date().toISOString())}`); setText('[data-audit-api-status]',`API OK · ${health.freshness?.status || 'unknown'}`); } catch (error) { setText('[data-audit-api-status]', `API hata: ${error.message}`); }
  }
  $('[data-audit-refresh]').addEventListener('click', refresh); $('[data-audit-runtime]').addEventListener('change', refresh); $('[data-audit-type]').addEventListener('change', refresh); refresh(); window.setInterval(refresh, 15000);
})();

(function () {
  const root = document.querySelector('[data-live-dashboard]');
  if (!root) return;

  const $ = (selector) => root.querySelector(selector);
  const esc = (value) => String(value ?? '—').replace(/[&<>"']/g, (char) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#039;'}[char]));
  const shortTime = (value) => {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return esc(value);
    return date.toLocaleString('tr-TR', { day:'2-digit', month:'2-digit', hour:'2-digit', minute:'2-digit' });
  };
  const relative = (value) => {
    if (!value) return '—';
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) return esc(value);
    const seconds = Math.max(0, Math.round((Date.now() - date.getTime()) / 1000));
    if (seconds < 60) return `${seconds}s önce`;
    if (seconds < 3600) return `${Math.round(seconds / 60)}dk önce`;
    if (seconds < 86400) return `${Math.round(seconds / 3600)}sa önce`;
    return `${Math.round(seconds / 86400)}g önce`;
  };
  const number = (value, digits = 2) => value == null || Number.isNaN(Number(value)) ? '—' : Number(value).toFixed(digits);
  function setText(selector, value) { const node = $(selector); if (node) node.textContent = value; }

  function renderGate(execution) {
    const locked = !execution.live_orders_enabled;
    const banner = $('[data-live-gate]');
    banner.classList.toggle('gate-open', !locked);
    setText('[data-live-gate-title]', locked ? 'Gerçek emir gate’i kapalı.' : 'Gerçek emir gate’i açık — gözlem modu korunuyor.');
    setText('[data-live-gate-reasons]', (execution.gate_reasons || []).join(' · ') || 'Approval koşulları sağlandı.');
    setText('[data-live-gate-tag]', locked ? 'LOCKED' : 'ARMED');
  }

  function renderActivity(rows) {
    const node = $('[data-live-activity]');
    if (!rows.length) {
      node.innerHTML = '<div class="empty-state"><i class="ph ph-chart-bar"></i><span>Runtime activity verisi yok.</span></div>';
      return;
    }
    const max = Math.max(...rows.map((row) => Number(row.checks || 0) + Number(row.heartbeat || 0) + Number(row.queued || 0) + Number(row.ignored || 0)), 1);
    node.innerHTML = `<div class="activity-bars">${rows.map((row) => {
      const checks = Number(row.checks || 0);
      const heartbeat = Number(row.heartbeat || 0);
      const queued = Number(row.queued || 0);
      const ignored = Number(row.ignored || 0);
      const height = Math.max(3, Math.round(((checks + heartbeat + queued + ignored) / max) * 100));
      return `<div class="activity-column" data-tooltip="${esc(row.label)} · ${checks} karar · ${heartbeat} heartbeat · ${queued} queue"><div class="activity-value">${checks || ''}</div><div class="activity-bar-track"><span class="activity-bar-fill" style="height:${height}%"></span><span class="activity-bar-mark positive" style="height:${Math.max(0, Math.round((Number(row.positive || 0) / Math.max(checks, 1)) * 100))}%"></span></div><span class="activity-label">${esc(row.label)}</span></div>`;
    }).join('')}</div><div class="activity-legend"><span><i class="legend-dot cyan"></i>decision</span><span><i class="legend-dot green"></i>positive</span><span><i class="legend-dot muted"></i>heartbeat</span></div>`;
  }

  function renderData(pipeline) {
    const node = $('[data-live-data]');
    const rows = [
      ['WebSocket', pipeline.ws_recent, pipeline.last_ws_event],
      ['Raw klines', pipeline.raw_klines_ok, pipeline.last_ws_event],
      ['Market context', pipeline.market_context_enabled, pipeline.market_context && pipeline.market_context.updated_at],
    ];
    const ready = rows.filter((row) => row[1]).length;
    const dot = $('[data-live-data-dot]');
    dot.className = `status-dot ${ready === rows.length ? 'good' : ready ? 'warn' : 'bad'}`;
    node.innerHTML = rows.map(([label, ok, stamp]) => `<div class="data-health-row"><span><i class="status-dot ${ok ? 'good' : 'bad'}"></i>${label}</span><strong>${ok ? 'OK' : 'BLOCKED'}</strong><small>${relative(stamp)}</small></div>`).join('') + `<div class="data-health-footer"><span>${Number(pipeline.candle_count || 0)} candle</span><span>${Number(pipeline.raw_klines_failures || 0)} REST fail</span><span>${number(pipeline.last_skew_bps, 2)} bps skew</span></div>`;
  }

  function renderPosition(position) {
    const node = $('[data-live-position]');
    if (!position) {
      node.innerHTML = '<div class="position-empty"><i class="ph ph-minus-circle"></i><strong>Pozisyon yok</strong><span>Primary runtime şu anda maruziyet taşımıyor.</span></div>';
      return;
    }
    const side = position.side || position.direction || '—';
    node.innerHTML = `<div class="position-live"><span class="side ${String(side).toLowerCase()}">${esc(side)}</span><strong>${esc(position.symbol || 'SOL/USDT')}</strong><span>size ${esc(position.size ?? position.amount ?? '—')}</span><span>entry ${esc(position.entry_price ?? position.entryPrice ?? '—')}</span></div>`;
  }

  function renderRisk(risk) {
    const node = $('[data-live-risk-detail]');
    const rows = [
      ['Daily PnL', `${number(risk.daily_pnl, 2)}%`],
      ['Daily trades', risk.daily_trades ?? 0],
      ['Highest balance', number(risk.highest_balance, 2)],
      ['Open exposure', Object.keys(risk.open_exposure || {}).length ? Object.keys(risk.open_exposure).join(', ') : 'none'],
      ['Pause until', risk.pause_until ? shortTime(risk.pause_until) : 'not paused'],
      ['Open positions', risk.open_positions ?? 0],
    ];
    node.innerHTML = rows.map(([label, value]) => `<div><span>${esc(label)}</span><strong>${esc(value)}</strong></div>`).join('');
  }

  function renderEvents(events) {
    const filter = $('[data-live-event-filter]').value;
    const filtered = filter === 'all' ? events : events.filter((event) => filter === 'signal_decision' ? event.event_type === filter : String(event.decision_state || '').startsWith('block_') || String(event.reason || '').includes('block'));
    const node = $('[data-live-events]');
    node.innerHTML = filtered.slice(0, 35).map((event) => `<div class="event-row" title="${esc(event.reason || '')}"><span class="event-time">${shortTime(event.ts)}</span><span class="event-label">${esc(event.event_type || 'event')}</span><span class="event-detail">${esc(event.symbol || '')}${event.primary_signal ? ` · ${esc(event.primary_signal)}` : ''}${event.decision_state ? ` · ${esc(event.decision_state)}` : ''}${event.reason ? ` · ${esc(event.reason)}` : ''}</span><span class="event-tf">${esc((event.candle_time || '').slice(11, 16))}</span></div>`).join('') || '<div class="empty-state"><i class="ph ph-list-dashes"></i><span>Bu filtrede event yok.</span></div>';
  }

  function render(data, envelope) {
    const metrics = data.metrics || {};
    const totals = data.totals || {};
    const config = data.config || {};
    const risk = data.risk || {};
    setText('[data-live-balance]', number(metrics.balance, 2));
    setText('[data-live-balance-age]', `${data.freshness.status.toUpperCase()} · ${relative(data.freshness.latest_at)}`);
    setText('[data-live-checks]', totals.checks ?? 0);
    setText('[data-live-signals]', totals.signals ?? 0);
    setText('[data-live-trades]', totals.trades ?? 0);
    setText('[data-live-pnl]', `${number(totals.pnl, 2)}%`);
    setText('[data-live-wins]', totals.wins ?? 0);
    setText('[data-live-losses]', totals.losses ?? 0);
    setText('[data-live-risk]', risk.paused ? 'PAUSED' : data.freshness.status === 'stale' ? 'STALE' : 'READY');
    setText('[data-live-loss-streak]', risk.consecutive_losses ?? 0);
    setText('[data-live-open]', risk.open_positions ?? 0);
    setText('[data-live-symbol]', config.symbol || '—');
    setText('[data-live-timeframe]', config.timeframe || '—');
    setText('[data-live-leverage]', config.leverage == null ? '—' : `${config.leverage}x`);
    setText('[data-live-dry-run]', config.dry_run ? 'ON' : 'OFF');
    setText('[data-live-primary]', config.primary || '—');
    setText('[data-live-shadow]', config.shadow || '—');
    setText('[data-live-updated]', `Son okuma ${shortTime(data.generated_at)}`);
    setText('[data-live-api-status]', `API OK · ${envelope?.freshness?.status || 'unknown'} · ${shortTime(data.generated_at)}`);
    renderGate(data.execution || {});
    renderPosition(data.position);
    renderActivity(data.activity || []);
    renderData(data.data_pipeline || {});
    renderRisk(risk);
    renderEvents(data.events || []);
  }

  async function refresh() {
    const button = $('[data-live-refresh]');
    button.classList.add('is-loading');
    try {
      const response = await fetch('/api/live/summary', { cache: 'no-store' });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json();
      render(payload.data || payload, payload);
    } catch (error) {
      setText('[data-live-api-status]', `API hata: ${error.message}`);
    } finally {
      button.classList.remove('is-loading');
    }
  }

  $('[data-live-refresh]').addEventListener('click', refresh);
  $('[data-live-event-filter]').addEventListener('change', refresh);
  refresh();
  window.setInterval(refresh, 8000);
})();
