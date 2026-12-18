import React from 'react'
import {
  BarElement, CategoryScale, Chart as ChartJS, Legend, LinearScale, LineElement, PointElement, Tooltip,
} from 'chart.js'
import { Bar, Line } from 'react-chartjs-2'
import { colors } from '../theme.js'

ChartJS.register(CategoryScale, LinearScale, BarElement, LineElement, PointElement, Tooltip, Legend)
ChartJS.defaults.font.family = 'inherit'
ChartJS.defaults.color = colors.text

const base = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { position: 'bottom', labels: { boxWidth: 12 } } },
  scales: { x: { grid: { display: false } }, y: { grid: { color: colors.grid }, beginAtZero: true } },
}

export function GroupedBars({ labels, datasets, max = 1 }) {
  const options = { ...base, scales: { ...base.scales, y: { ...base.scales.y, max } } }
  return (
    <div className="chart">
      <Bar data={{ labels, datasets }} options={options} />
    </div>
  )
}

export function HorizontalBars({ labels, values, barColors, xTitle, guides = [] }) {
  const options = {
    responsive: true,
    maintainAspectRatio: false,
    indexAxis: 'y',
    plugins: { legend: { display: false } },
    scales: {
      x: { grid: { color: colors.grid }, beginAtZero: true, title: { display: Boolean(xTitle), text: xTitle } },
      y: { grid: { display: false } },
    },
  }
  return (
    <div className="chart chart-tall">
      <Bar data={{ labels, datasets: [{ data: values, backgroundColor: barColors, borderRadius: 3 }] }} options={options} />
      {guides.length > 0 && (
        <p className="muted chart-note">
          {guides.map((g) => `${g.label}: PSI ≥ ${g.value}`).join('   ')}
        </p>
      )}
    </div>
  )
}

export function Lines({ labels, datasets }) {
  const options = { ...base, scales: { ...base.scales, y: { ...base.scales.y, max: 1 } } }
  return (
    <div className="chart">
      <Line data={{ labels, datasets }} options={options} />
    </div>
  )
}
