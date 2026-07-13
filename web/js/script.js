/* =====================================================================
   BSP Inventory & Forecasting Dashboard — script.js
   Loads dashboard_data.json + forecast_by_material.json
   ===================================================================== */

const CHART_COLORS = {
  amber: '#ff7a30', amberSoft: '#ffb066', molten: '#ff4d4d',
  steelBlue: '#4da3e0', okGreen: '#3ecf8e', warnYellow: '#f4c542',
  grid: 'rgba(255,255,255,0.06)', text: '#9aa1ad',
  deptColors: ['#4da3e0', '#3ecf8e', '#f4c542', '#ff7a30', '#a78bfa', '#f472b6', '#34d399', '#fb923c', '#c084fc']
};

Chart.defaults.font.family = "'Inter', sans-serif";
Chart.defaults.color = CHART_COLORS.text;
Chart.defaults.borderColor = CHART_COLORS.grid;

let DASHBOARD = null;
let FORECASTS = null;
let trendChartInst = null;
let categoryChartInst = null;
let forecastChartInst = null;
let maChartInst = null;
let deptChartInst = null;
let currentTrendRange = 'daily';

async function init() {
  startClock();
  try {
    const [dashRes, fcRes] = await Promise.all([
      fetch('data/processed/dashboard_data.json?v=7'), fetch('data/processed/forecast_by_material.json?v=7'),
    ]);
    DASHBOARD = await dashRes.json();
    FORECASTS = await fcRes.json();
  } catch (err) {
    document.getElementById('tickerContent').textContent = 'Error loading data files.';
    return;
  }

  document.getElementById('asOfDate').textContent = 'Data as of ' + DASHBOARD.kpis.as_of_date;
  document.getElementById('footerMape').textContent = DASHBOARD.kpis.model_avg_mape_pct + '%';
  document.getElementById('trainingMode').textContent = (DASHBOARD.kpis.training_mode || 'auto').toUpperCase() + ' ML Engine';

  renderKPIs();
  renderTicker();
  renderTrendChart();
  renderCategoryChart();
  populateMaterialSelect();
  renderGauges();
  renderReorderTable();
  renderSparklines();
  populateMaMaterialSelect();
  renderTrainingLog();
  renderDeptChart();

  const initialMaterial = document.getElementById('materialSelect').value;
  if (initialMaterial) {
    selectMaterial(initialMaterial, true);
  }

  document.querySelectorAll('.toggle-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.toggle-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentTrendRange = btn.dataset.range;
      renderTrendChart();
    });
  });

  document.getElementById('materialSelect').addEventListener('change', (e) => {
    selectMaterial(e.target.value, true);
  });
  document.getElementById('maMaterialSelect').addEventListener('change', (e) => {
    renderMaChart(e.target.value);
  });
  document.getElementById('tableSearch').addEventListener('input', (e) => {
    filterReorderTable(e.target.value);
  });
}

function startClock() {
  const el = document.getElementById('liveClock');
  function tick() { el.textContent = new Date().toLocaleTimeString('en-IN', { hour12: false }); }
  tick(); setInterval(tick, 1000);
}

function switchTab(tabId, el) {
  document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
  el.classList.add('active');
  document.getElementById('tab-' + tabId).classList.add('active');
}

function fmtINR(num) {
  if (num >= 10000000) return '₹' + (num / 10000000).toFixed(2) + ' Cr';
  if (num >= 100000) return '₹' + (num / 100000).toFixed(2) + ' L';
  return '₹' + Math.round(num).toLocaleString('en-IN');
}

function renderKPIs() {
  const k = DASHBOARD.kpis;
  const cards = [
    { label: '<i class="fa-solid fa-boxes-stacked"></i> Tracked', value: k.total_materials, unit: 'SKUs', cls: 'kpi-card--blue', sub: 'All materials' },
    { label: '<i class="fa-solid fa-coins"></i> Value', value: fmtINR(k.total_inventory_value), unit: '', cls: '', sub: 'Current stock value' },
    { label: '<i class="fa-solid fa-circle-exclamation"></i> Critical', value: k.critical_stockouts, unit: 'items', cls: 'kpi-card--danger', sub: 'Zero stock on hand' },
    { label: '<i class="fa-solid fa-cart-plus"></i> Reorder Now', value: k.materials_needing_reorder, unit: 'items', cls: 'kpi-card--warn', sub: 'Action required' },
    { label: '<i class="fa-solid fa-shield-halved"></i> Healthy', value: k.healthy_materials, unit: 'items', cls: 'kpi-card--ok', sub: '30+ days cover' },
    { label: '<i class="fa-solid fa-brain"></i> Accuracy', value: (100 - (k.model_avg_mape_pct || 0)).toFixed(1), unit: '%', cls: 'kpi-card--blue', sub: 'Prophet MAPE' },
  ];
  document.getElementById('kpiStrip').innerHTML = cards.map(c => `<div class="kpi-card ${c.cls}"><div class="kpi-label">${c.label}</div><div class="kpi-value">${c.value}<span class="unit">${c.unit}</span></div><div class="kpi-sub">${c.sub}</div></div>`).join('');
}

function renderTicker() {
  const critical = DASHBOARD.materials.filter(m => m.Risk_Level.startsWith('Critical'));
  const high = DASHBOARD.materials.filter(m => m.Risk_Level.startsWith('High'));
  const items = [...critical, ...high].map(m => `<span class="tk-mat">${m.Material_Name}</span> — ${m.Risk_Level}: ${m.Days_Of_Stock_Remaining}d cover left. Reorder Qty: ${m.Suggested_Order_Qty}T <span class="sep">&#9670;</span>`);
  const content = items.length ? items.join(' ') : 'All materials within healthy stock range.';
  document.getElementById('tickerContent').innerHTML = content + content + content + content;
}

function selectMaterial(materialId, preventScroll = false) {
  document.getElementById('materialSelect').value = materialId;
  document.getElementById('maMaterialSelect').value = materialId;

  renderForecastChart(materialId);
  renderMaChart(materialId);

  document.querySelectorAll('.gauge-row').forEach(r => r.classList.toggle('active-gauge', r.dataset.id === materialId));
  document.querySelectorAll('#reorderTableBody tr').forEach(r => r.classList.toggle('active-row', r.dataset.id === materialId));
  document.querySelectorAll('.sparkline-card').forEach(r => r.style.borderColor = r.dataset.id === materialId ? CHART_COLORS.amber : 'transparent');

  if (!preventScroll) {
    document.getElementById('forecastExplorer').scrollIntoView({ behavior: 'smooth', block: 'start' });
    switchTab('forecasts', document.querySelectorAll('.nav-tab')[1]);
  }
}

function populateMaterialSelect() {
  const sorted = [...DASHBOARD.materials].sort((a, b) => a.Days_Of_Stock_Remaining - b.Days_Of_Stock_Remaining);
  document.getElementById('materialSelect').innerHTML = sorted.map(m => `<option value="${m.Material_ID}">${m.Material_ID} — ${m.Material_Name}</option>`).join('');
}

function populateMaMaterialSelect() {
  const sorted = [...DASHBOARD.materials].sort((a, b) => a.Days_Of_Stock_Remaining - b.Days_Of_Stock_Remaining);
  document.getElementById('maMaterialSelect').innerHTML = sorted.map(m => `<option value="${m.Material_ID}">${m.Material_ID} — ${m.Material_Name}</option>`).join('');
}

function renderForecastChart(materialId) {
  let fullSeries = FORECASTS[materialId];
  const meta = DASHBOARD.materials.find(m => m.Material_ID === materialId);
  if (!fullSeries || !meta) return;

  const firstForecastIdxFull = fullSeries.findIndex(r => r.Type === 'forecast');
  let startIndex = 0;
  if (firstForecastIdxFull > 180) {
    startIndex = firstForecastIdxFull - 180;
  }
  const series = fullSeries.slice(startIndex);

  const labels = series.map(r => r.Date);
  const actual = series.map(r => r.Type === 'history' ? r.Actual_Issued : null);

  const predicted_hist = series.map(r => r.Type === 'history' ? r.Predicted_Issued : null);
  const predicted_future = series.map(r => r.Type === 'forecast' ? r.Predicted_Issued : null);

  const firstForecastIdx = series.findIndex(r => r.Type === 'forecast');
  if (firstForecastIdx > 0 && predicted_hist[firstForecastIdx - 1] !== null) {
    predicted_future[firstForecastIdx - 1] = predicted_hist[firstForecastIdx - 1];
  }

  const upper = series.map(r => r.Upper);
  const lower = series.map(r => r.Lower);

  if (forecastChartInst) forecastChartInst.destroy();
  forecastChartInst = new Chart(document.getElementById('forecastChart'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Upper CI', data: upper, borderColor: 'transparent', backgroundColor: 'rgba(255,122,48,0.08)', fill: '+1', pointRadius: 0, tension: 0.25 },
        { label: '_lower', data: lower, borderColor: 'transparent', backgroundColor: 'rgba(255,122,48,0.08)', fill: false, pointRadius: 0, tension: 0.25 },
        { label: 'Actual', data: actual, borderColor: CHART_COLORS.steelBlue, backgroundColor: CHART_COLORS.steelBlue, pointRadius: 0, borderWidth: 2, tension: 0.25, spanGaps: true },
        { label: 'Forecast (Past Six Months)', data: predicted_hist, borderColor: CHART_COLORS.okGreen, borderDash: [3, 3], pointRadius: 0, borderWidth: 2, tension: 0.25, spanGaps: true },
        { label: 'Forecast (Next 60 Days)', data: predicted_future, borderColor: CHART_COLORS.amber, backgroundColor: CHART_COLORS.amber, borderDash: [5, 3], pointRadius: 0, borderWidth: 3, tension: 0.25, spanGaps: true },
      ],
    },
    options: {
      responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { filter: i => i.text !== '_lower' && i.text !== 'Upper CI' } } },
      scales: { x: { grid: { display: false } }, y: { grid: { color: CHART_COLORS.grid } } },
    },
  });

  const reorderClass = meta.Reorder_Now ? 'flag' : 'flag-ok';
  document.getElementById('forecastReadout').innerHTML = `
    <div class="readout-item"><div class="r-label">Current Stock</div><div class="r-value">${Math.round(meta.Current_Stock)} units</div></div>
    <div class="readout-item"><div class="r-label">Avg Forecast Demand / Day</div><div class="r-value">${meta.Avg_Daily_Demand_Forecast}</div></div>
    <div class="readout-item"><div class="r-label">Days Remaining</div><div class="r-value ${meta.Days_Of_Stock_Remaining <= 10 ? 'flag' : ''}">${meta.Days_Of_Stock_Remaining} d</div></div>
    <div class="readout-item"><div class="r-label">Shortage Date</div><div class="r-value ${meta.Projected_Shortage_Date ? 'flag' : 'flag-ok'}">${meta.Projected_Shortage_Date || 'None'}</div></div>
    <div class="readout-item"><div class="r-label">Reorder</div><div class="r-value ${reorderClass}">${meta.Reorder_Now ? 'ORDER NOW' : 'Healthy'}</div></div>
    <div class="readout-item"><div class="r-label">MAPE</div><div class="r-value">${meta.Forecast_MAPE_Pct || 'N/A'}%</div></div>
  `;
}

function renderSparklines() {
  const grid = document.getElementById('sparklineGrid');
  grid.innerHTML = DASHBOARD.materials.map(m => `
    <div class="sparkline-card" data-id="${m.Material_ID}" onclick="selectMaterial('${m.Material_ID}')">
      <div class="sparkline-title">${m.Material_Name}</div>
      <div class="sparkline-sub">${m.Risk_Level.split(' - ')[1] || m.Risk_Level}</div>
      <div class="sparkline-canvas-wrap"><canvas id="spark_${m.Material_ID}"></canvas></div>
    </div>
  `).join('');

  DASHBOARD.materials.forEach(m => {
    const series = FORECASTS[m.Material_ID];
    if (!series) return;
    const actual = series.map(r => r.Type === 'history' ? r.Actual_Issued : null);
    const pred = series.map(r => r.Predicted_Issued);
    new Chart(document.getElementById(`spark_${m.Material_ID}`), {
      type: 'line',
      data: {
        labels: series.map(r => ''),
        datasets: [
          { data: actual, borderColor: CHART_COLORS.steelBlue, borderWidth: 1, pointRadius: 0, tension: 0.1 },
          { data: pred, borderColor: CHART_COLORS.amber, borderDash: [2, 2], borderWidth: 1, pointRadius: 0, tension: 0.1 }
        ]
      },
      options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { enabled: false } }, scales: { x: { display: false }, y: { display: false } } }
    });
  });
}

function calculateMA(data, windowSize) {
  let result = [];
  for (let i = 0; i < data.length; i++) {
    if (i < windowSize - 1) {
      result.push(null);
    } else {
      let sum = 0;
      for (let j = 0; j < windowSize; j++) {
        sum += data[i - j];
      }
      result.push(sum / windowSize);
    }
  }
  return result;
}

function renderMaChart(materialId) {
  const series = FORECASTS[materialId];
  if (!series) return;
  const historySeries = series.filter(r => r.Type === 'history');
  const labels = historySeries.map(r => r.Date.slice(5));
  const actual = historySeries.map(r => r.Actual_Issued);

  const ma7 = calculateMA(actual, 7);
  const ma14 = calculateMA(actual, 14);

  if (maChartInst) maChartInst.destroy();
  maChartInst = new Chart(document.getElementById('maChart'), {
    type: 'line',
    data: {
      labels,
      datasets: [
        { label: 'Actual Daily', data: actual, borderColor: 'rgba(255,255,255,0.1)', borderWidth: 1, pointRadius: 0 },
        { label: '7-Day MA', data: ma7, borderColor: CHART_COLORS.steelBlue, borderWidth: 2, pointRadius: 0, tension: 0.3 },
        { label: '14-Day MA', data: ma14, borderColor: CHART_COLORS.amber, borderWidth: 2, pointRadius: 0, tension: 0.3 },
      ]
    },
    options: { responsive: true, maintainAspectRatio: false, scales: { x: { grid: { display: false } } } }
  });
}

function renderDeptChart() {
  const data = DASHBOARD.department_breakdown;
  if (!data || !data.length) return;
  const labels = data.map(d => d.Department);
  const vals = data.map(d => d.Total_Issued || d.Total_Closing_Stock);

  const sliceLabelPlugin = {
    id: 'sliceLabelPlugin',
    afterDraw: (chart) => {
      const ctx = chart.ctx;
      chart.data.datasets.forEach((dataset, i) => {
        chart.getDatasetMeta(i).data.forEach((datapoint, index) => {
          const val = dataset.data[index];
          if (val > 0) {
            const pos = datapoint.tooltipPosition();
            ctx.fillStyle = '#ffffff';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.font = 'bold 12px Inter';
            ctx.fillText(Math.round(val) + 'T', pos.x, pos.y);
          }
        });
      });
    }
  };

  if (deptChartInst) deptChartInst.destroy();
  deptChartInst = new Chart(document.getElementById('deptChart'), {
    type: 'doughnut',
    data: {
      labels,
      datasets: [{ data: vals, backgroundColor: CHART_COLORS.deptColors, borderColor: '#1b1f26', borderWidth: 2 }]
    },
    options: { responsive: true, maintainAspectRatio: false, cutout: '55%', plugins: { legend: { position: 'right', labels: { color: CHART_COLORS.text, font: { size: 13 }, generateLabels: (chart) => { const data = chart.data; if (data.labels.length && data.datasets.length) { return data.labels.map((label, i) => { const val = data.datasets[0].data[i]; return { text: `${label}: ${Math.round(val)}T`, fontColor: CHART_COLORS.text, fillStyle: data.datasets[0].backgroundColor[i], strokeStyle: 'transparent', hidden: isNaN(data.datasets[0].data[i]), index: i }; }); } return []; } } } } },
    plugins: [sliceLabelPlugin]
  });
}

function renderTrainingLog() {
  const tbody = document.getElementById('trainingLogBody');
  tbody.innerHTML = DASHBOARD.materials.map(m => `
    <tr>
      <td>${m.Material_Name}</td>
      <td>${m.Last_Trained_On || 'Unknown'}</td>
      <td>${DASHBOARD.kpis.training_mode === 'continue' ? '<span class="badge-soft" style="color:var(--ok-green)">Incremental</span>' : '<span class="badge-soft" style="color:var(--warn-yellow)">Scratch</span>'}</td>
      <td class="mono">Full History</td>
      <td class="mono">${m.Forecast_MAPE_Pct || '--'}%</td>
    </tr>
  `).join('');
}

function renderTrendChart() {
  const ctx = document.getElementById('trendChart').getContext('2d');
  let data;
  if (currentTrendRange === 'daily') {
    data = DASHBOARD.daily_trend;
  } else {
    data = DASHBOARD.monthly_trend;
  }

  const labels = data.map(d => d.Date || d.Month);
  const issued = data.map(d => d.Type === 'history' ? d.Total_Issued : null);
  const received = data.map(d => d.Total_Received || null);

  const predicted_hist = data.map(d => d.Type === 'history' ? d.Total_Predicted : null);
  const predicted_future = data.map(d => d.Type === 'forecast' ? d.Total_Predicted : null);

  const firstForecastIdx = data.findIndex(d => d.Type === 'forecast');
  if (firstForecastIdx > 0 && predicted_hist[firstForecastIdx - 1] !== null) {
    predicted_future[firstForecastIdx - 1] = predicted_hist[firstForecastIdx - 1];
  }

  const customTooltip = {
    callbacks: {
      afterBody: function (context) {
        const idx = context[0].dataIndex;
        const top5 = data[idx].Top_5;
        if (!top5 || !top5.length) return '';
        let str = '\nTop 5 Consumers:\n';
        top5.forEach(item => {
          str += `• ${item.name}: ${item.qty}T\n`;
        });
        return str;
      }
    }
  };

  if (trendChartInst) trendChartInst.destroy();
  trendChartInst = new Chart(ctx, {
    type: 'line', data: {
      labels, datasets: [
        { label: 'Issued (Actual)', data: issued, borderColor: CHART_COLORS.steelBlue, backgroundColor: CHART_COLORS.steelBlue, borderWidth: 2, pointRadius: 0, tension: 0.25, spanGaps: true },
        { label: 'Forecast (Past 6 Months)', data: predicted_hist, borderColor: CHART_COLORS.okGreen, borderDash: [3, 3], borderWidth: 2, pointRadius: 0, tension: 0.25, spanGaps: true },
        { label: 'Forecast (Next 60 Days)', data: predicted_future, borderColor: CHART_COLORS.amber, borderDash: [5, 3], borderWidth: 3, pointRadius: 0, tension: 0.25, spanGaps: true }
      ]
    }, options: { responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales: { x: { grid: { display: false } } }, plugins: { tooltip: customTooltip } }
  });
}

function renderCategoryChart() {
  const data = DASHBOARD.category_breakdown;
  const palette = [CHART_COLORS.amber, CHART_COLORS.steelBlue, CHART_COLORS.okGreen, CHART_COLORS.warnYellow];
  if (categoryChartInst) categoryChartInst.destroy();
  categoryChartInst = new Chart(document.getElementById('categoryChart'), {
    type: 'doughnut', data: { labels: data.map(d => d.Category), datasets: [{ data: data.map(d => d.Total_Value), backgroundColor: palette, borderColor: '#1b1f26', borderWidth: 3 }] },
    options: { responsive: true, maintainAspectRatio: false, cutout: '68%', plugins: { legend: { display: false } } }
  });
  document.getElementById('categoryLegend').innerHTML = data.map((d, i) => `<div class="legend-item" style="width: 100%; display: flex; justify-content: space-between;"><span style="display:flex; align-items:center; gap:6px;"><span class="legend-dot" style="background:${palette[i]}"></span>${d.Category}</span><span style="font-weight: bold;">₹${(d.Total_Value / 100000).toFixed(1)}L (${d.Material_Count} items)</span></div>`).join('');
}

function renderGauges() {
  document.getElementById('gaugeList').innerHTML = [...DASHBOARD.materials].sort((a, b) => a.Days_Of_Stock_Remaining - b.Days_Of_Stock_Remaining).slice(0, 10).map(m => {
    let color = m.Risk_Level.startsWith('Critical') ? CHART_COLORS.molten : m.Risk_Level.startsWith('High') ? CHART_COLORS.warnYellow : CHART_COLORS.okGreen;
    return `<div class="gauge-row" data-id="${m.Material_ID}" onclick="selectMaterial('${m.Material_ID}')"><div class="gauge-info"><div class="gauge-name">${m.Material_Name}</div></div><div class="gauge-bar-wrap"><div class="gauge-bar-fill" style="width:${Math.min(100, m.Days_Of_Stock_Remaining / 30 * 100)}%; background:${color}"></div></div><div class="gauge-days mono">${m.Days_Of_Stock_Remaining}d</div></div>`;
  }).join('');
}

function renderReorderTable() {
  document.getElementById('reorderTableBody').innerHTML = [...DASHBOARD.materials].sort((a, b) => a.Days_Of_Stock_Remaining - b.Days_Of_Stock_Remaining).map(m => `
    <tr data-search="${(m.Material_Name + ' ' + m.Department).toLowerCase()}" data-id="${m.Material_ID}" onclick="selectMaterial('${m.Material_ID}')">
      <td><div class="mat-name">${m.Material_Name}</div><div class="mat-id">${m.Material_ID}</div></td>
      <td>${m.Category}</td><td class="text-end mono">${Math.round(m.Current_Stock)}</td><td class="text-end mono">${Math.round(m.Reorder_Level)}</td><td class="text-end mono">${m.Days_Of_Stock_Remaining}</td>
      <td><span class="risk-pill ${m.Risk_Level.startsWith('Critical') ? 'risk-critical' : m.Risk_Level.startsWith('High') ? 'risk-high' : 'risk-low'}">${m.Risk_Level.split(' - ')[1]}</span></td>
      <td class="text-end mono">${m.Suggested_Order_Qty}</td><td class="mono">${m.Lead_Time_Days}d</td>
    </tr>`).join('');
}

function filterReorderTable(query) {
  const q = query.trim().toLowerCase();
  document.querySelectorAll('#reorderTableBody tr').forEach(tr => { tr.style.display = tr.dataset.search.includes(q) ? '' : 'none'; });
}

document.addEventListener('DOMContentLoaded', init);
