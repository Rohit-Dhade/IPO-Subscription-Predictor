// Tab Switching Logic
const tabs = document.querySelectorAll('.tab');
const tabContents = document.querySelectorAll('.tab-content');

tabs.forEach(tab => {
    tab.addEventListener('click', () => {
        tabs.forEach(t => t.classList.remove('active'));
        tabContents.forEach(c => c.classList.remove('active'));
        
        tab.classList.add('active');
        document.getElementById(tab.dataset.tab).classList.add('active');
    });
});

// Load Top Stats
async function loadStats() {
    try {
        const res = await fetch('/api/stats');
        const data = await res.json();
        document.getElementById('stat-accuracy').textContent = data.model_accuracy;
        document.getElementById('stat-roc').textContent = data.roc_auc;
        document.getElementById('stat-ipos').textContent = data.total_ipos;
        document.getElementById('stat-oversub').textContent = data.oversubscribed;
    } catch(e) { console.error("Error loading stats:", e); }
}
loadStats();

let scatterChartVar;
let barChartVar;

async function initCharts() {
    try {
        const res = await fetch('/api/historical-data');
        const data = await res.json();
        
        const scatterCtx = document.getElementById('scatterChart').getContext('2d');
        const barCtx = document.getElementById('barChart').getContext('2d');
        
        const oversubscribedPoints = data.scatter.filter(d => d.oversubscribed === 1).map(d => ({x: d['Offer Price'], y: d['Issue_Size(crores)']}));
        const undersubscribedPoints = data.scatter.filter(d => d.oversubscribed === 0).map(d => ({x: d['Offer Price'], y: d['Issue_Size(crores)']}));
        
        Chart.defaults.color = '#999999';
        Chart.defaults.font.family = 'Inter';

        scatterChartVar = new Chart(scatterCtx, {
            type: 'scatter',
            data: {
                datasets: [
                    {
                        label: 'Oversubscribed',
                        data: oversubscribedPoints,
                        backgroundColor: 'rgba(255, 255, 255, 0.4)',
                        pointBorderColor: 'transparent',
                        pointRadius: 4
                    },
                    {
                        label: 'Undersubscribed',
                        data: undersubscribedPoints,
                        backgroundColor: 'rgba(51, 51, 51, 0.6)',
                        pointBorderColor: 'transparent',
                        pointRadius: 4
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: { display: true, text: 'Issue Size vs Offer Price', color: '#f0f0f0' },
                    legend: { labels: { color: '#999999' } }
                },
                scales: {
                    x: { title: { display: true, text: 'Offer Price (₹)' }, grid: { color: '#2a2a2a' } },
                    y: { title: { display: true, text: 'Issue Size (Crores)' }, grid: { color: '#2a2a2a' } }
                }
            }
        });

        const labels = data.yearly.map(d => d.Year);
        const totals = data.yearly.map(d => d.total_ipos);
        const overSubs = data.yearly.map(d => d.oversubscribed_count);

        barChartVar = new Chart(barCtx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Total IPOs',
                        data: totals,
                        backgroundColor: 'rgba(51, 51, 51, 0.7)',
                    },
                    {
                        label: 'Oversubscribed',
                        data: overSubs,
                        backgroundColor: 'rgba(229, 229, 229, 0.8)',
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    title: { display: true, text: 'IPO Trends by Year', color: '#f0f0f0' },
                    legend: { labels: { color: '#999999' } }
                },
                scales: {
                    x: { grid: { display: false } },
                    y: { grid: { color: '#2a2a2a' } }
                }
            }
        });
    } catch(e) { console.error("Error loading charts:", e); }
}
initCharts();

document.getElementById('ipoForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    // UI Elements
    const btn = document.getElementById('predictBtn');
    const resultContent = document.getElementById('resultContent');
    const statusEl = document.getElementById('resultStatus');
    const probabilityText = document.getElementById('probabilityText');
    const confValue = document.getElementById('confidenceValue');
    const momValueEl = document.getElementById('momentumValue');
    
    // Form Values
    const payload = {
        issue_size: document.getElementById('issue_size').value,
        offer_price: document.getElementById('offer_price').value,
        year: document.getElementById('year').value,
        month: document.getElementById('month').value
    };

    // State Loading
    btn.classList.add('btn-loading');
    btn.disabled = true;

    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        
        const data = await res.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            return;
        }

        // Show result panel
        resultContent.classList.remove('hidden');
        
        // Update values
        const prob = (data.probability * 100).toFixed(1);
        probabilityText.textContent = `${prob}%`;
        
        // Status text 
        statusEl.textContent = data.status;
        statusEl.className = data.prediction === 1 ? 'status-success' : 'status-danger';
        
        // Confidence
        if (prob > 80 || prob < 20) confValue.textContent = 'High';
        else if (prob > 60 || prob < 40) confValue.textContent = 'Medium';
        else confValue.textContent = 'Low';
        
        // Market Momentum
        if (momValueEl) {
            const momPercent = (data.momentum * 100).toFixed(0);
            if (data.momentum > 0.6) {
                momValueEl.textContent = `${momPercent}% (Hot Market)`;
            } else if (data.momentum < 0.4) {
                momValueEl.textContent = `${momPercent}% (Cold Market)`;
            } else {
                momValueEl.textContent = `${momPercent}% (Neutral)`;
            }
        }
        
        // Update Scatter Chart with new prediction
        if (scatterChartVar) {
            if(scatterChartVar.data.datasets.length > 2) {
                scatterChartVar.data.datasets.pop();
            }
            scatterChartVar.data.datasets.push({
                label: 'Your Predicted IPO',
                data: [{ x: parseFloat(payload.offer_price), y: parseFloat(payload.issue_size) }],
                backgroundColor: data.prediction === 1 ? '#ffffff' : '#ef4444',
                borderColor: '#ffffff',
                borderWidth: 2,
                pointStyle: 'rectRot',
                pointRadius: 10,
                pointHoverRadius: 12
            });
            scatterChartVar.update();
        }

    } catch (err) {
        alert('Failed to connect to the server.');
    } finally {
        btn.classList.remove('btn-loading');
        btn.disabled = false;
    }
});
