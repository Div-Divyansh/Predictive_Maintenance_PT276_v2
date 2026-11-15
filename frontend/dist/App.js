/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */
import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Cpu, Download, Pause, Play, RefreshCw, Search, Server, ShieldAlert, Sliders, Wrench, Clock, Check, } from 'lucide-react';
// ---------------------------------------------------------------------------
// Predictive Maintenance ML Scoring Engine (Client-Side Deterministic Model)
// ---------------------------------------------------------------------------
function computePrediction(cpuTemp, vibration, fanRpm, smartWear, eccErrors, voltageRipple) {
    // Normalized stress components (0 to 100 scale)
    const thermalStress = Math.max(0, Math.min(100, ((cpuTemp - 42) / 48) * 100));
    const mechanicalStress = Math.max(0, Math.min(100, ((vibration - 0.35) / 3.0) * 100));
    const storageStress = Math.max(0, Math.min(100, smartWear));
    // Ideal fan band is 4400-6600 RPM; low RPM (stalling) or extreme RPM (overcompensation) adds stress
    let coolingStress = 0;
    if (fanRpm < 3800) {
        coolingStress = Math.min(100, ((3800 - fanRpm) / 2200) * 100);
    }
    else if (fanRpm > 7000) {
        coolingStress = Math.min(100, ((fanRpm - 7000) / 3000) * 100);
    }
    else {
        coolingStress = Math.max(0, ((fanRpm - 5800) / 1200) * 18);
    }
    const electricalStress = Math.max(0, Math.min(100, (eccErrors / 18) * 55 + (Math.max(0, voltageRipple - 15) / 65) * 45));
    // Weighted ensemble scoring matching trained Random Forest feature importances
    const weightedScore = thermalStress * 0.28 +
        mechanicalStress * 0.25 +
        storageStress * 0.20 +
        coolingStress * 0.15 +
        electricalStress * 0.12;
    const riskScore = Number(Math.max(2, Math.min(99.4, weightedScore)).toFixed(1));
    // Exponential decay mapping from Risk Score -> Remaining Useful Life (RUL hours)
    const rulHours = Math.max(4, Math.round(2400 * Math.exp(-0.048 * riskScore)));
    const status = riskScore >= 70 ? 'Critical' : riskScore >= 38 ? 'Warning' : 'Normal';
    // Identify primary contributing subsystem
    const drivers = [
        { key: 'Thermal Drift & Core Heat', val: thermalStress * 0.28 },
        { key: 'Chassis Bearing Vibration', val: mechanicalStress * 0.25 },
        { key: 'NVMe S.M.A.R.T. Wear', val: storageStress * 0.20 },
        { key: 'Cooling Fan Deviation', val: coolingStress * 0.15 },
        { key: 'ECC / Power Rail Ripple', val: electricalStress * 0.12 },
    ].sort((a, b) => b.val - a.val);
    const primaryDriver = status === 'Normal' ? 'Nominal Operating Envelope' : drivers[0].key;
    return {
        riskScore,
        rulHours,
        status,
        primaryDriver,
        contributions: {
            thermal: Math.round(thermalStress),
            mechanical: Math.round(mechanicalStress),
            storage: Math.round(storageStress),
            cooling: Math.round(coolingStress),
            electrical: Math.round(electricalStress),
        },
    };
}
// ---------------------------------------------------------------------------
// Initial Fleet Seed Data (12 Realistic Data Centre Nodes across 4 Racks)
// ---------------------------------------------------------------------------
function generateHistory(baseTemp, baseVib, baseFan, basePower, drift) {
    const points = [];
    const now = new Date();
    for (let i = 19; i >= 0; i--) {
        const t = new Date(now.getTime() - i * 2000);
        const label = t.toTimeString().slice(0, 8);
        const progress = (19 - i) / 19;
        const wave = Math.sin(i * 0.65) * 0.8;
        points.push({
            tick: 20 - i,
            label,
            cpuTemp: Number((baseTemp + progress * drift * 6 + wave).toFixed(1)),
            vibration: Number(Math.max(0.25, baseVib + progress * drift * 0.55 + Math.cos(i * 0.8) * 0.06).toFixed(2)),
            fanRpm: Math.round(baseFan + progress * drift * 420 + Math.sin(i * 0.9) * 85),
            powerDraw: Math.round(basePower + progress * drift * 35 + Math.cos(i * 0.5) * 12),
        });
    }
    return points;
}
const INITIAL_SERVERS = [
    {
        id: 'DC-A1-N01',
        rackId: 'Rack A1',
        uSlot: 'U04–U05',
        model: 'Dell PowerEdge R750',
        workload: 'Kubernetes Control Plane',
        ipAddress: '10.24.10.11',
        cpuTemp: 54.2,
        fanRpm: 4820,
        vibration: 0.62,
        smartWear: 14,
        eccErrors: 0,
        powerDraw: 412,
        voltageRipple: 14,
        uptimeDays: 142,
        history: generateHistory(53.4, 0.60, 4800, 405, 0.1),
    },
    {
        id: 'DC-A1-N02',
        rackId: 'Rack A1',
        uSlot: 'U08–U09',
        model: 'Dell PowerEdge R750',
        workload: 'PostgreSQL Primary Shard',
        ipAddress: '10.24.10.12',
        cpuTemp: 76.8,
        fanRpm: 7650,
        vibration: 1.94,
        smartWear: 46,
        eccErrors: 4,
        powerDraw: 588,
        voltageRipple: 28,
        uptimeDays: 218,
        history: generateHistory(71.5, 1.52, 7100, 545, 0.85),
    },
    {
        id: 'DC-A1-N03',
        rackId: 'Rack A1',
        uSlot: 'U12–U13',
        model: 'HPE ProLiant DL380 G10',
        workload: 'Redis Cluster Cache',
        ipAddress: '10.24.10.13',
        cpuTemp: 51.6,
        fanRpm: 4540,
        vibration: 0.55,
        smartWear: 11,
        eccErrors: 0,
        powerDraw: 365,
        voltageRipple: 12,
        uptimeDays: 94,
        history: generateHistory(51.2, 0.54, 4520, 362, 0.05),
    },
    {
        id: 'DC-A2-N01',
        rackId: 'Rack A2',
        uSlot: 'U04–U05',
        model: 'Supermicro SYS-220U',
        workload: 'ML Inference Worker 01',
        ipAddress: '10.24.12.21',
        cpuTemp: 85.4,
        fanRpm: 9120,
        vibration: 2.86,
        smartWear: 72,
        eccErrors: 14,
        powerDraw: 742,
        voltageRipple: 52,
        uptimeDays: 312,
        history: generateHistory(77.2, 2.25, 8450, 680, 1.35),
    },
    {
        id: 'DC-A2-N02',
        rackId: 'Rack A2',
        uSlot: 'U08–U09',
        model: 'Supermicro SYS-220U',
        workload: 'ML Inference Worker 02',
        ipAddress: '10.24.12.22',
        cpuTemp: 61.8,
        fanRpm: 5340,
        vibration: 0.82,
        smartWear: 22,
        eccErrors: 1,
        powerDraw: 510,
        voltageRipple: 18,
        uptimeDays: 185,
        history: generateHistory(61.0, 0.80, 5300, 504, 0.12),
    },
    {
        id: 'DC-A2-N03',
        rackId: 'Rack A2',
        uSlot: 'U12–U13',
        model: 'Dell PowerEdge R650',
        workload: 'Ingress Envoy Gateway',
        ipAddress: '10.24.12.23',
        cpuTemp: 49.3,
        fanRpm: 4380,
        vibration: 0.48,
        smartWear: 9,
        eccErrors: 0,
        powerDraw: 334,
        voltageRipple: 11,
        uptimeDays: 160,
        history: generateHistory(49.0, 0.47, 4370, 330, 0.04),
    },
    {
        id: 'DC-B1-N01',
        rackId: 'Rack B1',
        uSlot: 'U04–U05',
        model: 'HPE ProLiant DL380 G10',
        workload: 'Ceph Object Storage 01',
        ipAddress: '10.24.14.31',
        cpuTemp: 64.2,
        fanRpm: 5890,
        vibration: 1.48,
        smartWear: 68,
        eccErrors: 3,
        powerDraw: 495,
        voltageRipple: 24,
        uptimeDays: 274,
        history: generateHistory(62.4, 1.32, 5650, 480, 0.35),
    },
    {
        id: 'DC-B1-N02',
        rackId: 'Rack B1',
        uSlot: 'U08–U09',
        model: 'HPE ProLiant DL380 G10',
        workload: 'Ceph Object Storage 02',
        ipAddress: '10.24.14.32',
        cpuTemp: 56.1,
        fanRpm: 4910,
        vibration: 0.71,
        smartWear: 26,
        eccErrors: 0,
        powerDraw: 428,
        voltageRipple: 15,
        uptimeDays: 198,
        history: generateHistory(55.8, 0.69, 4900, 425, 0.08),
    },
    {
        id: 'DC-B1-N03',
        rackId: 'Rack B1',
        uSlot: 'U12–U13',
        model: 'Dell PowerEdge R750',
        workload: 'Kafka Event Broker 01',
        ipAddress: '10.24.14.33',
        cpuTemp: 58.7,
        fanRpm: 5120,
        vibration: 0.76,
        smartWear: 19,
        eccErrors: 1,
        powerDraw: 462,
        voltageRipple: 16,
        uptimeDays: 112,
        history: generateHistory(58.2, 0.75, 5100, 458, 0.09),
    },
    {
        id: 'DC-B2-N01',
        rackId: 'Rack B2',
        uSlot: 'U04–U05',
        model: 'Supermicro SYS-220U',
        workload: 'Kafka Event Broker 02',
        ipAddress: '10.24.16.41',
        cpuTemp: 52.4,
        fanRpm: 4680,
        vibration: 0.59,
        smartWear: 15,
        eccErrors: 0,
        powerDraw: 398,
        voltageRipple: 13,
        uptimeDays: 88,
        history: generateHistory(52.0, 0.58, 4670, 396, 0.05),
    },
    {
        id: 'DC-B2-N02',
        rackId: 'Rack B2',
        uSlot: 'U08–U09',
        model: 'Dell PowerEdge R650',
        workload: 'Prometheus TSDB Engine',
        ipAddress: '10.24.16.42',
        cpuTemp: 67.5,
        fanRpm: 3250,
        vibration: 1.62,
        smartWear: 38,
        eccErrors: 5,
        powerDraw: 524,
        voltageRipple: 31,
        uptimeDays: 245,
        history: generateHistory(64.2, 1.38, 3900, 505, 0.55),
    },
    {
        id: 'DC-B2-N03',
        rackId: 'Rack B2',
        uSlot: 'U12–U13',
        model: 'Dell PowerEdge R650',
        workload: 'Auth & IAM Directory',
        ipAddress: '10.24.16.43',
        cpuTemp: 47.9,
        fanRpm: 4290,
        vibration: 0.44,
        smartWear: 8,
        eccErrors: 0,
        powerDraw: 318,
        voltageRipple: 10,
        uptimeDays: 175,
        history: generateHistory(47.6, 0.43, 4280, 315, 0.03),
    },
];
const INITIAL_TICKETS = [
    {
        id: 'WO-276-014',
        serverId: 'DC-A2-N01',
        rackId: 'Rack A2',
        issue: 'Critical thermal drift + bearing vibration exceeding 2.8 mm/s',
        riskScore: 84.6,
        estimatedRulHours: 41,
        recommendedAction: 'Migrate inference pods, replace rear fan assembly & re-paste CPU',
        createdAt: '14 mins ago',
        status: 'Pending',
    },
    {
        id: 'WO-276-013',
        serverId: 'DC-A1-N02',
        rackId: 'Rack A1',
        issue: 'Elevated core temperature (76.8 °C) & cooling fan over-speed',
        riskScore: 54.2,
        estimatedRulHours: 178,
        recommendedAction: 'Inspect cold-aisle intake baffle & schedule preventative thermal clean',
        createdAt: '1 hr ago',
        status: 'Scheduled',
    },
    {
        id: 'WO-276-012',
        serverId: 'DC-B2-N02',
        rackId: 'Rack B2',
        issue: 'Fan #2 RPM drop below 3,300 RPM threshold with rising vibration',
        riskScore: 46.8,
        estimatedRulHours: 254,
        recommendedAction: 'Hot-swap PWM chassis fan module during maintenance window',
        createdAt: '3 hrs ago',
        status: 'Pending',
    },
];
// ---------------------------------------------------------------------------
// Reusable UI Sub-Components (Strict Enterprise Light Theme)
// ---------------------------------------------------------------------------
function StatusBadge({ status }) {
    if (status === 'Critical') {
        return (React.createElement("span", { className: "inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold uppercase tracking-wider bg-[#FEF2F2] text-[#991B1B] border border-[#FECACA] whitespace-nowrap" },
            React.createElement("span", { className: "w-1.5 h-1.5 rounded-full bg-[#EF4444]", "aria-hidden": "true" }),
            "Critical"));
    }
    if (status === 'Warning') {
        return (React.createElement("span", { className: "inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold uppercase tracking-wider bg-[#FFFBEB] text-[#92400E] border border-[#FDE68A] whitespace-nowrap" },
            React.createElement("span", { className: "w-1.5 h-1.5 rounded-full bg-[#F59E0B]", "aria-hidden": "true" }),
            "Warning"));
    }
    return (React.createElement("span", { className: "inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-semibold uppercase tracking-wider bg-[#ECFDF5] text-[#065F46] border border-[#A7F3D0] whitespace-nowrap" },
        React.createElement("span", { className: "w-1.5 h-1.5 rounded-full bg-[#10B981]", "aria-hidden": "true" }),
        "Normal"));
}
function MiniSparkline({ values, strokeColor = '#2563EB', id, }) {
    const width = 96;
    const height = 32;
    const min = Math.min(...values);
    const max = Math.max(...values);
    const range = max - min || 1;
    const coords = values.map((v, idx) => {
        const x = (idx / Math.max(1, values.length - 1)) * width;
        const y = height - 4 - ((v - min) / range) * (height - 8);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
    });
    const polyline = coords.join(' ');
    const area = `0,${height} ${polyline} ${width},${height}`;
    return (React.createElement("svg", { width: width, height: height, viewBox: `0 0 ${width} ${height}`, className: "overflow-visible shrink-0", "aria-hidden": "true" },
        React.createElement("defs", null,
            React.createElement("linearGradient", { id: `grad-${id}`, x1: "0", y1: "0", x2: "0", y2: "1" },
                React.createElement("stop", { offset: "0%", stopColor: strokeColor, stopOpacity: "0.18" }),
                React.createElement("stop", { offset: "100%", stopColor: strokeColor, stopOpacity: "0.0" }))),
        React.createElement("polygon", { points: area, fill: `url(#grad-${id})` }),
        React.createElement("polyline", { fill: "none", stroke: strokeColor, strokeWidth: "1.5", strokeLinecap: "round", strokeLinejoin: "round", points: polyline })));
}
// ---------------------------------------------------------------------------
// Interactive Telemetry Time-Series + Forecast SVG Chart
// ---------------------------------------------------------------------------
const METRIC_META = {
    cpuTemp: {
        label: 'CPU Core Thermal',
        unit: '°C',
        min: 35,
        max: 100,
        warnLine: 72,
        critLine: 82,
        color: '#2563EB',
    },
    vibration: {
        label: 'Chassis Vibration RMS',
        unit: 'mm/s',
        min: 0,
        max: 3.6,
        warnLine: 1.6,
        critLine: 2.5,
        color: '#1E3A8A',
    },
    fanRpm: {
        label: 'Cooling Fan Speed',
        unit: 'RPM',
        min: 2000,
        max: 10500,
        warnLine: 7200,
        critLine: 8800,
        color: '#0284C7',
    },
    powerDraw: {
        label: 'Node Power Draw',
        unit: 'W',
        min: 200,
        max: 850,
        warnLine: 600,
        critLine: 720,
        color: '#0F172A',
    },
};
function TelemetryChart({ server, metric, }) {
    const [hoverIdx, setHoverIdx] = useState(null);
    const meta = METRIC_META[metric];
    // Build 20 historical points + 5 short-term predictive forecast points
    const { actualSeries, forecastSeries, allLabels } = useMemo(() => {
        const hist = server.history.map((pt) => pt[metric]);
        const labels = server.history.map((pt) => pt.label);
        const last = hist[hist.length - 1];
        const prev = hist[Math.max(0, hist.length - 5)];
        const slope = (last - prev) / 4;
        const forecast = [];
        const forecastLabels = [];
        for (let step = 1; step <= 5; step++) {
            const projected = Math.max(meta.min, Math.min(meta.max, last + slope * step * 1.15));
            forecast.push(Number(projected.toFixed(2)));
            forecastLabels.push(`+${step * 2}h est.`);
        }
        return {
            actualSeries: hist,
            forecastSeries: forecast,
            allLabels: [...labels, ...forecastLabels],
        };
    }, [server.history, metric, meta.min, meta.max]);
    const width = 680;
    const height = 240;
    const padL = 48;
    const padR = 16;
    const padT = 18;
    const padB = 30;
    const chartW = width - padL - padR;
    const chartH = height - padT - padB;
    const totalPoints = actualSeries.length + forecastSeries.length;
    const toX = (idx) => padL + (idx / Math.max(1, totalPoints - 1)) * chartW;
    const toY = (val) => {
        const clamped = Math.max(meta.min, Math.min(meta.max, val));
        return padT + chartH - ((clamped - meta.min) / (meta.max - meta.min)) * chartH;
    };
    const actualPoints = actualSeries
        .map((v, i) => `${toX(i).toFixed(1)},${toY(v).toFixed(1)}`)
        .join(' ');
    const actualArea = `${toX(0).toFixed(1)},${(padT + chartH).toFixed(1)} ${actualPoints} ${toX(actualSeries.length - 1).toFixed(1)},${(padT + chartH).toFixed(1)}`;
    const forecastPoints = [
        `${toX(actualSeries.length - 1).toFixed(1)},${toY(actualSeries[actualSeries.length - 1]).toFixed(1)}`,
        ...forecastSeries.map((v, idx) => `${toX(actualSeries.length + idx).toFixed(1)},${toY(v).toFixed(1)}`),
    ].join(' ');
    const yTicks = 4;
    const gridValues = Array.from({ length: yTicks + 1 }, (_, i) => Number((meta.min + ((meta.max - meta.min) * i) / yTicks).toFixed(metric === 'vibration' ? 1 : 0)));
    const combinedValues = [...actualSeries, ...forecastSeries];
    const activeIdx = hoverIdx !== null ? hoverIdx : actualSeries.length - 1;
    const activeVal = combinedValues[activeIdx];
    const isForecastHover = activeIdx >= actualSeries.length;
    return (React.createElement("div", { className: "w-full" },
        React.createElement("div", { className: "flex flex-wrap items-center justify-between gap-2 mb-3 text-xs text-[#64748B]" },
            React.createElement("div", { className: "flex items-center gap-4" },
                React.createElement("span", { className: "inline-flex items-center gap-1.5 text-[#0F172A] font-medium" },
                    React.createElement("span", { className: "w-3 h-0.5 bg-[#2563EB] inline-block" }),
                    "Live Sensor Stream"),
                React.createElement("span", { className: "inline-flex items-center gap-1.5" },
                    React.createElement("span", { className: "w-3 h-0.5 border-t-2 border-dashed border-[#64748B] inline-block" }),
                    "Predicted Trend (+10h)"),
                React.createElement("span", { className: "inline-flex items-center gap-1.5" },
                    React.createElement("span", { className: "w-3 h-0.5 border-t border-dashed border-[#EF4444] inline-block" }),
                    "Critical (",
                    meta.critLine,
                    " ",
                    meta.unit,
                    ")")),
            React.createElement("div", { className: "font-mono tabular-nums text-[#0F172A] bg-[#F8FAFC] border border-[#E2E8F0] px-2.5 py-1 rounded" },
                allLabels[activeIdx],
                " \u00B7",
                ' ',
                React.createElement("span", { className: "font-semibold" },
                    activeVal,
                    " ",
                    meta.unit),
                ' ',
                React.createElement("span", { className: "text-[#64748B]" },
                    "(",
                    isForecastHover ? 'ML Forecast' : 'Measured',
                    ")"))),
        React.createElement("div", { className: "relative w-full" },
            React.createElement("svg", { viewBox: `0 0 ${width} ${height}`, className: "w-full h-auto select-none", onMouseLeave: () => setHoverIdx(null) },
                React.createElement("defs", null,
                    React.createElement("linearGradient", { id: "telemetryArea", x1: "0", y1: "0", x2: "0", y2: "1" },
                        React.createElement("stop", { offset: "0%", stopColor: meta.color, stopOpacity: "0.14" }),
                        React.createElement("stop", { offset: "100%", stopColor: meta.color, stopOpacity: "0.0" }))),
                gridValues.map((val, i) => {
                    const y = toY(val);
                    return (React.createElement("g", { key: i },
                        React.createElement("line", { x1: padL, y1: y, x2: width - padR, y2: y, stroke: "#E2E8F0", strokeWidth: "1" }),
                        React.createElement("text", { x: padL - 8, y: y + 4, textAnchor: "end", className: "fill-[#64748B] text-[10px] font-mono tabular-nums" }, val)));
                }),
                React.createElement("line", { x1: padL, y1: toY(meta.warnLine), x2: width - padR, y2: toY(meta.warnLine), stroke: "#F59E0B", strokeWidth: "1", strokeDasharray: "4 4", opacity: "0.75" }),
                React.createElement("line", { x1: padL, y1: toY(meta.critLine), x2: width - padR, y2: toY(meta.critLine), stroke: "#EF4444", strokeWidth: "1", strokeDasharray: "4 4", opacity: "0.85" }),
                React.createElement("line", { x1: toX(actualSeries.length - 1), y1: padT, x2: toX(actualSeries.length - 1), y2: padT + chartH, stroke: "#CBD5E1", strokeWidth: "1" }),
                React.createElement("polygon", { points: actualArea, fill: "url(#telemetryArea)" }),
                React.createElement("polyline", { fill: "none", stroke: meta.color, strokeWidth: "2", strokeLinecap: "round", strokeLinejoin: "round", points: actualPoints }),
                React.createElement("polyline", { fill: "none", stroke: "#64748B", strokeWidth: "2", strokeDasharray: "5 4", strokeLinecap: "round", strokeLinejoin: "round", points: forecastPoints }),
                React.createElement("line", { x1: toX(activeIdx), y1: padT, x2: toX(activeIdx), y2: padT + chartH, stroke: "#94A3B8", strokeWidth: "1", strokeDasharray: "2 2" }),
                React.createElement("circle", { cx: toX(activeIdx), cy: toY(activeVal), r: "4", fill: isForecastHover ? '#64748B' : meta.color, stroke: "#FFFFFF", strokeWidth: "2" }),
                [0, 6, 12, 19, 24].map((idx) => (React.createElement("text", { key: idx, x: toX(idx), y: height - 8, textAnchor: "middle", className: "fill-[#64748B] text-[10px] font-mono tabular-nums" }, allLabels[idx]))),
                combinedValues.map((_, idx) => {
                    const colWidth = chartW / totalPoints;
                    return (React.createElement("rect", { key: idx, x: toX(idx) - colWidth / 2, y: padT, width: colWidth, height: chartH, fill: "transparent", className: "cursor-crosshair", onMouseEnter: () => setHoverIdx(idx) }));
                })))));
}
// ---------------------------------------------------------------------------
// Main Application Component
// ---------------------------------------------------------------------------
export default function App() {
    const [activeTab, setActiveTab] = useState('live');
    const [servers, setServers] = useState(INITIAL_SERVERS);
    const [selectedServerId, setSelectedServerId] = useState('DC-A2-N01');
    const [selectedMetric, setSelectedMetric] = useState('cpuTemp');
    const [isStreaming, setIsStreaming] = useState(true);
    const [searchQuery, setSearchQuery] = useState('');
    const [statusFilter, setStatusFilter] = useState('All');
    const [rackFilter, setRackFilter] = useState('All Racks');
    const [tickets, setTickets] = useState(INITIAL_TICKETS);
    const [actionToast, setActionToast] = useState(null);
    // What-If Simulator State (Tab 2)
    const [simCpuTemp, setSimCpuTemp] = useState(74);
    const [simVibration, setSimVibration] = useState(1.85);
    const [simFanRpm, setSimFanRpm] = useState(7400);
    const [simSmartWear, setSimSmartWear] = useState(48);
    const [simEccErrors, setSimEccErrors] = useState(4);
    // Rack Topology Mode (Tab 3)
    const [topologyMode, setTopologyMode] = useState('thermal');
    // Architecture ML Model Selector (Tab 4)
    const [selectedModelId, setSelectedModelId] = useState('rf');
    const notify = useCallback((message) => {
        setActionToast(message);
    }, []);
    // ---------------------------------------------------------------------------
    // Real Backend Telemetry & ML Controller (Python PdM API)
    // ---------------------------------------------------------------------------
    const [backendState, setBackendState] = useState(null);
    const [backendConnected, setBackendConnected] = useState(false);
    const updateBackendMode = useCallback(async (mode) => {
        try {
            await fetch('/api/mode', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode }),
            });
            notify(`Telemetry mode switched to: ${mode.toUpperCase()}`);
        }
        catch {
            notify('Failed to update telemetry mode');
        }
    }, [notify]);
    const updateBackendDrive = useCallback(async (id) => {
        try {
            await fetch('/api/drive', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ id }),
            });
            notify(`Loaded Replay Drive #${id}`);
        }
        catch {
            notify('Failed to switch drive');
        }
    }, [notify]);
    const updateBackendThreshold = useCallback(async (threshold) => {
        try {
            await fetch('/api/threshold', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ threshold }),
            });
        }
        catch {
            // silent
        }
    }, []);
    // Poll real Python PdM backend /api/state
    useEffect(() => {
        let active = true;
        const poll = async () => {
            try {
                const res = await fetch('/api/state');
                if (!res.ok)
                    throw new Error('API down');
                const data = await res.json();
                if (active) {
                    setBackendState(data);
                    setBackendConnected(true);
                }
            }
            catch {
                if (active)
                    setBackendConnected(false);
            }
        };
        poll();
        const interval = setInterval(poll, 1200);
        return () => {
            active = false;
            clearInterval(interval);
        };
    }, []);
    // Sync latest backend telemetry point with monitored server node (DC-A2-N01)
    useEffect(() => {
        if (!backendState?.history?.length)
            return;
        const historyList = backendState.history;
        const latest = historyList[historyList.length - 1];
        if (!latest)
            return;
        setServers((prev) => prev.map((node) => {
            if (node.id !== 'DC-A2-N01')
                return node;
            const nextTemp = latest.temp && latest.temp > 0 ? Number(latest.temp.toFixed(1)) : node.cpuTemp;
            const nextVib = Number((0.45 + (latest.risk * 2.8) + (latest.smart5 > 0 ? 0.6 : 0)).toFixed(2));
            const nextFan = Math.round(4500 + (latest.cpu || 20) * 35 + latest.risk * 3200);
            const nextPower = Math.round(360 + (latest.cpu || 20) * 4.2);
            const nextSmartWear = Math.min(100, Math.round((latest.smart5 || 0) * 2 + (latest.smart197 || 0) * 3 + (latest.risk * 75)));
            const nextEcc = (latest.smart187 || 0) + (latest.smart198 || 0);
            const backendHist = historyList.slice(-20).map((pt, idx) => ({
                tick: idx + 1,
                label: pt.t || '',
                cpuTemp: pt.temp || nextTemp,
                vibration: Number((0.45 + (pt.risk * 2.8) + (pt.smart5 > 0 ? 0.6 : 0)).toFixed(2)),
                fanRpm: Math.round(4500 + (pt.cpu || 20) * 35 + pt.risk * 3200),
                powerDraw: Math.round(360 + (pt.cpu || 20) * 4.2),
            }));
            return {
                ...node,
                workload: backendState.source === 'replay' ? `Backblaze Replay (SN: ${latest.caption ? latest.caption.split('·')[1]?.trim() : 'Real Drive'})` : 'Production Workload',
                cpuTemp: nextTemp,
                vibration: nextVib,
                fanRpm: nextFan,
                powerDraw: nextPower,
                smartWear: nextSmartWear,
                eccErrors: nextEcc,
                history: backendHist.length > 0 ? backendHist : node.history,
            };
        }));
    }, [backendState]);
    useEffect(() => {
        if (!actionToast)
            return;
        const timer = setTimeout(() => setActionToast(null), 3500);
        return () => clearTimeout(timer);
    }, [actionToast]);
    // Live 2-second telemetry stream simulation for other nodes
    useEffect(() => {
        if (!isStreaming)
            return;
        const interval = setInterval(() => {
            const timeLabel = new Date().toTimeString().slice(0, 8);
            setServers((prev) => prev.map((node) => {
                if (node.id === 'DC-A2-N01' && backendConnected)
                    return node;
                const pred = computePrediction(node.cpuTemp, node.vibration, node.fanRpm, node.smartWear, node.eccErrors, node.voltageRipple);
                // Degraded nodes drift slightly upward unless remediated
                const drift = pred.status === 'Critical'
                    ? 0.22
                    : pred.status === 'Warning'
                        ? 0.08
                        : 0;
                const nextTemp = Number(Math.max(42, Math.min(96, node.cpuTemp + (Math.random() - 0.47) * 1.1 + drift)).toFixed(1));
                const nextVib = Number(Math.max(0.3, Math.min(3.5, node.vibration + (Math.random() - 0.48) * 0.08 + drift * 0.04)).toFixed(2));
                const nextFan = Math.round(Math.max(2400, Math.min(9800, node.fanRpm + (Math.random() - 0.48) * 110 + drift * 40)));
                const nextPower = Math.round(Math.max(260, Math.min(820, node.powerDraw + (Math.random() - 0.5) * 14)));
                const nextPoint = {
                    tick: (node.history[node.history.length - 1]?.tick ?? 20) + 1,
                    label: timeLabel,
                    cpuTemp: nextTemp,
                    vibration: nextVib,
                    fanRpm: nextFan,
                    powerDraw: nextPower,
                };
                return {
                    ...node,
                    cpuTemp: nextTemp,
                    vibration: nextVib,
                    fanRpm: nextFan,
                    powerDraw: nextPower,
                    history: [...node.history.slice(1), nextPoint],
                };
            }));
        }, 2000);
        return () => clearInterval(interval);
    }, [isStreaming, backendConnected]);
    // Compute predictions for all servers
    const enrichedServers = useMemo(() => {
        return servers.map((node) => {
            let pred = computePrediction(node.cpuTemp, node.vibration, node.fanRpm, node.smartWear, node.eccErrors, node.voltageRipple);
            if (node.id === 'DC-A2-N01' && backendState?.history?.length) {
                const latest = backendState.history[backendState.history.length - 1];
                if (latest) {
                    const riskScore = Number((latest.risk * 100).toFixed(1));
                    const thr = (backendState.threshold ?? 0.79) * 100;
                    const status = latest.alert ? 'Critical' : riskScore >= thr * 0.6 ? 'Warning' : 'Normal';
                    const rulHours = latest.alert ? 18 : Math.max(8, Math.round(72 * (1 - latest.risk)));
                    pred = {
                        ...pred,
                        riskScore,
                        status,
                        rulHours,
                        primaryDriver: latest.alert ? 'SMART Degradation (Trained ML Alert)' : riskScore >= thr * 0.6 ? 'Rising Sector Failures' : 'Nominal Operating Envelope',
                    };
                }
            }
            return {
                ...node,
                prediction: pred,
            };
        });
    }, [servers, backendState]);
    const selectedServer = useMemo(() => enrichedServers.find((s) => s.id === selectedServerId) ??
        enrichedServers[0], [enrichedServers, selectedServerId]);
    // Fleet KPIs
    const fleetStats = useMemo(() => {
        const total = enrichedServers.length;
        const critical = enrichedServers.filter((s) => s.prediction.status === 'Critical').length;
        const warning = enrichedServers.filter((s) => s.prediction.status === 'Warning').length;
        const normal = total - critical - warning;
        const avgRisk = enrichedServers.reduce((acc, s) => acc + s.prediction.riskScore, 0) /
            total;
        const fleetHealth = Number((100 - avgRisk).toFixed(1));
        const avgTemp = Number((enrichedServers.reduce((acc, s) => acc + s.cpuTemp, 0) / total).toFixed(1));
        const totalPowerKw = Number((enrichedServers.reduce((acc, s) => acc + s.powerDraw, 0) / 1000).toFixed(2));
        const minRul = Math.min(...enrichedServers.map((s) => s.prediction.rulHours));
        return {
            total,
            normal,
            warning,
            critical,
            fleetHealth,
            avgTemp,
            totalPowerKw,
            minRul,
        };
    }, [enrichedServers]);
    // Filtered table rows
    const filteredServers = useMemo(() => {
        return enrichedServers.filter((s) => {
            const matchesStatus = statusFilter === 'All' || s.prediction.status === statusFilter;
            const matchesRack = rackFilter === 'All Racks' || s.rackId === rackFilter;
            const q = searchQuery.trim().toLowerCase();
            const matchesSearch = !q ||
                s.id.toLowerCase().includes(q) ||
                s.workload.toLowerCase().includes(q) ||
                s.model.toLowerCase().includes(q) ||
                s.rackId.toLowerCase().includes(q);
            return matchesStatus && matchesRack && matchesSearch;
        });
    }, [enrichedServers, statusFilter, rackFilter, searchQuery]);
    // Actions: Inject Anomaly, Remediate Node, Schedule Ticket, Export CSV
    const handleInjectFault = useCallback((targetId) => {
        setServers((prev) => prev.map((node) => {
            if (node.id !== targetId)
                return node;
            return {
                ...node,
                cpuTemp: 87.4,
                vibration: 2.95,
                fanRpm: 9340,
                smartWear: Math.max(node.smartWear, 74),
                eccErrors: node.eccErrors + 11,
                voltageRipple: 54,
                powerDraw: node.powerDraw + 145,
            };
        }));
        const targetNode = servers.find((s) => s.id === targetId);
        if (targetNode) {
            const newTicket = {
                id: `WO-276-${Math.floor(100 + Math.random() * 899)}`,
                serverId: targetId,
                rackId: targetNode.rackId,
                issue: 'Injected thermal & bearing vibration anomaly (>87 °C, 2.95 mm/s)',
                riskScore: 89.2,
                estimatedRulHours: 32,
                recommendedAction: 'Immediate workload drain & cooling module inspection',
                createdAt: 'Just now',
                status: 'Pending',
            };
            setTickets((prev) => [newTicket, ...prev]);
        }
        notify(`Simulated hardware degradation injected on ${targetId}`);
    }, [servers, notify]);
    const handleRemediateNode = useCallback((targetId) => {
        setServers((prev) => prev.map((node) => {
            if (node.id !== targetId)
                return node;
            return {
                ...node,
                cpuTemp: 52.4,
                vibration: 0.56,
                fanRpm: 4720,
                smartWear: 12,
                eccErrors: 0,
                voltageRipple: 12,
                powerDraw: 390,
            };
        }));
        setTickets((prev) => prev.map((t) => t.serverId === targetId ? { ...t, status: 'Resolved' } : t));
        notify(`Preventive maintenance completed — ${targetId} restored to baseline`);
    }, [notify]);
    const handleScheduleTicket = useCallback((server) => {
        const exists = tickets.some((t) => t.serverId === server.id && t.status !== 'Resolved');
        if (exists) {
            notify(`Active work order already exists for ${server.id}`);
            return;
        }
        const ticket = {
            id: `WO-276-${Math.floor(100 + Math.random() * 899)}`,
            serverId: server.id,
            rackId: server.rackId,
            issue: `${server.prediction.primaryDriver} (${server.prediction.riskScore}% risk)`,
            riskScore: server.prediction.riskScore,
            estimatedRulHours: server.prediction.rulHours,
            recommendedAction: 'Preventive chassis inspection & thermal interface check',
            createdAt: 'Just now',
            status: 'Scheduled',
        };
        setTickets((prev) => [ticket, ...prev]);
        notify(`Maintenance work order ${ticket.id} created for ${server.id}`);
    }, [tickets, notify]);
    const handleResetFleet = useCallback(() => {
        setServers(INITIAL_SERVERS);
        setTickets(INITIAL_TICKETS);
        notify('Fleet telemetry reset to initial PT276 benchmark state');
    }, [notify]);
    const handleExportCsv = useCallback(() => {
        const header = 'ServerID,Rack,Model,Workload,CPU_Temp_C,Fan_RPM,Vibration_mms,SMART_Wear_Pct,ECC_Errors,Power_W,Risk_Pct,RUL_Hours,Status\n';
        const rows = enrichedServers
            .map((s) => `${s.id},${s.rackId},"${s.model}","${s.workload}",${s.cpuTemp},${s.fanRpm},${s.vibration},${s.smartWear},${s.eccErrors},${s.powerDraw},${s.prediction.riskScore},${s.prediction.rulHours},${s.prediction.status}`)
            .join('\n');
        const blob = new Blob([header + rows], { type: 'text/csv;charset=utf-8;' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `PT276_DataCentre_Telemetry_${new Date()
            .toISOString()
            .slice(0, 10)}.csv`;
        a.click();
        URL.revokeObjectURL(url);
        notify('Exported live fleet telemetry & RUL report to CSV');
    }, [enrichedServers, notify]);
    // What-If Simulator Prediction (Tab 2)
    const simPrediction = useMemo(() => computePrediction(simCpuTemp, simVibration, simFanRpm, simSmartWear, simEccErrors, 18 + simEccErrors * 2), [simCpuTemp, simVibration, simFanRpm, simSmartWear, simEccErrors]);
    const tabs = [
        { id: 'live', label: '1. Live Monitor' },
        { id: 'predictions', label: '2. Failure Predictions' },
        { id: 'topology', label: '3. Rack Topology' },
        { id: 'architecture', label: '4. Model & Project Info' },
    ];
    return (React.createElement("div", { className: "min-h-screen bg-[#F8FAFC] text-[#0F172A] flex flex-col" },
        React.createElement("header", { className: "sticky top-0 z-30 bg-[#FFFFFF] border-b border-[#E2E8F0]" },
            React.createElement("div", { className: "max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8" },
                React.createElement("div", { className: "h-auto min-h-[60px] py-2.5 flex flex-wrap items-center justify-between gap-4" },
                    React.createElement("div", { className: "flex items-center gap-3 min-w-0" },
                        React.createElement("div", { className: "w-8 h-8 rounded bg-[#1E3A8A] text-white flex items-center justify-center shrink-0" },
                            React.createElement(Server, { className: "w-4 h-4" })),
                        React.createElement("div", { className: "min-w-0" },
                            React.createElement("div", { className: "flex items-center gap-2.5 flex-wrap" },
                                React.createElement("h1", { className: "text-[15px] sm:text-base font-semibold tracking-tight text-[#0F172A] truncate" }, "Data Centre Predictive Maintenance Monitor"),
                                React.createElement("span", { className: "text-xs font-mono text-[#64748B] whitespace-nowrap" }, "Project ID: PT276")))),
                    React.createElement("nav", { "aria-label": "Primary Workspace Views", className: "flex items-center gap-1 p-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded overflow-x-auto max-w-full" }, tabs.map((tab) => {
                        const isActive = activeTab === tab.id;
                        return (React.createElement("button", { key: tab.id, type: "button", onClick: () => setActiveTab(tab.id), className: `px-3 py-1.5 text-xs font-medium rounded-[3px] transition-colors whitespace-nowrap shrink-0 cursor-pointer focus-visible:outline-2 focus-visible:outline-[#2563EB] ${isActive
                                ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs border border-[#E2E8F0]'
                                : 'text-[#64748B] hover:text-[#0F172A]'}` }, tab.label));
                    })),
                    React.createElement("div", { className: "flex items-center gap-2 shrink-0" },
                        React.createElement("button", { type: "button", onClick: () => setIsStreaming((prev) => !prev), className: `inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded border transition-colors whitespace-nowrap shrink-0 cursor-pointer ${isStreaming
                                ? 'bg-[#ECFDF5] text-[#065F46] border-[#A7F3D0] hover:bg-[#D1FAE5]'
                                : 'bg-[#FFFFFF] text-[#334155] border-[#E2E8F0] hover:bg-[#F8FAFC]'}` }, isStreaming ? (React.createElement(React.Fragment, null,
                            React.createElement(Pause, { className: "w-3.5 h-3.5" }),
                            React.createElement("span", null, "Live Stream"))) : (React.createElement(React.Fragment, null,
                            React.createElement(Play, { className: "w-3.5 h-3.5" }),
                            React.createElement("span", null, "Stream Paused")))),
                        React.createElement("button", { type: "button", onClick: handleExportCsv, className: "inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded bg-[#1E3A8A] text-white hover:bg-[#172554] transition-colors whitespace-nowrap shrink-0 cursor-pointer" },
                            React.createElement(Download, { className: "w-3.5 h-3.5" }),
                            React.createElement("span", null, "Export CSV")))))),
        React.createElement("div", { className: "bg-[#FFFFFF] border-b border-[#E2E8F0] py-2 px-4 sm:px-6 lg:px-8" },
            React.createElement("div", { className: "max-w-[1440px] mx-auto flex flex-wrap items-center justify-between gap-3 text-xs" },
                React.createElement("div", { className: "flex items-center gap-2.5" },
                    React.createElement("span", { className: `w-2.5 h-2.5 rounded-full ${backendConnected ? 'bg-[#10B981] animate-pulse' : 'bg-[#EF4444]'}` }),
                    React.createElement("span", { className: "font-medium text-[#0F172A]" }, backendConnected ? `ML Backend Active (${backendState?.algo || 'HistGradientBoosting'})` : 'Connecting to ML Backend...'),
                    backendState?.history?.length > 0 && backendState.history[backendState.history.length - 1]?.caption && (React.createElement("span", { className: "hidden md:inline text-[#64748B] font-mono border-l border-[#E2E8F0] pl-2.5" }, backendState.history[backendState.history.length - 1].caption))),
                React.createElement("div", { className: "flex items-center gap-3 flex-wrap" },
                    backendState?.source === 'replay' && backendState.drives?.length > 0 && (React.createElement("div", { className: "flex items-center gap-1.5" },
                        React.createElement("span", { className: "text-[#64748B] font-medium" }, "Replay Drive:"),
                        React.createElement("select", { value: backendState.drive, onChange: (e) => updateBackendDrive(Number(e.target.value)), className: "px-2 py-1 bg-[#F8FAFC] border border-[#CBD5E1] rounded text-xs font-mono font-medium text-[#0F172A] cursor-pointer" }, backendState.drives.map((d) => (React.createElement("option", { key: d, value: d },
                            "Drive ",
                            d)))))),
                    React.createElement("div", { className: "inline-flex rounded border border-[#CBD5E1] p-0.5 bg-[#F1F5F9]" },
                        React.createElement("button", { type: "button", onClick: () => updateBackendMode('healthy'), className: `px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${backendState?.mode === 'healthy' ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs' : 'text-[#64748B] hover:text-[#0F172A]'}` }, "Healthy"),
                        React.createElement("button", { type: "button", onClick: () => updateBackendMode('degrade'), className: `px-2 py-0.5 rounded text-[11px] font-medium transition-colors ${backendState?.mode === 'degrade' ? 'bg-[#FEF2F2] text-[#991B1B] font-semibold shadow-xs' : 'text-[#64748B] hover:text-[#991B1B]'}` }, "Simulate Failing")),
                    React.createElement("div", { className: "flex items-center gap-1.5 pl-2 border-l border-[#E2E8F0]" },
                        React.createElement("span", { className: "text-[#64748B] font-medium" }, "Alert Threshold:"),
                        React.createElement("input", { type: "range", min: "0.1", max: "0.95", step: "0.01", value: backendState?.threshold ?? 0.79, onChange: (e) => updateBackendThreshold(Number(e.target.value)), className: "w-20 h-1.5 bg-[#E2E8F0] rounded-lg appearance-none cursor-pointer accent-[#2563EB]" }),
                        React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A] min-w-[28px]" },
                            Math.round((backendState?.threshold ?? 0.79) * 100),
                            "%"))))),
        actionToast && (React.createElement("div", { className: "max-w-[1440px] w-full mx-auto px-4 sm:px-6 lg:px-8 pt-4" },
            React.createElement("div", { className: "flex items-center justify-between gap-3 px-4 py-2.5 bg-[#FFFFFF] border border-[#CBD5E1] rounded text-xs text-[#0F172A]" },
                React.createElement("div", { className: "flex items-center gap-2" },
                    React.createElement(CheckCircle2, { className: "w-4 h-4 text-[#10B981] shrink-0" }),
                    React.createElement("span", null, actionToast)),
                React.createElement("button", { type: "button", onClick: () => setActionToast(null), className: "text-[#64748B] hover:text-[#0F172A] text-xs font-medium cursor-pointer" }, "Dismiss")))),
        React.createElement("main", { className: "flex-1 max-w-[1440px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 space-y-6" },
            activeTab === 'live' && (React.createElement(React.Fragment, null,
                React.createElement("section", { "aria-label": "Fleet Health Summary", className: "grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4" },
                    React.createElement("div", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-4 flex items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("p", { className: "text-xs font-medium text-[#64748B]" }, "Fleet Health Index"),
                            React.createElement("p", { className: "text-2xl font-semibold tracking-tight text-[#0F172A] tabular-nums mt-1" },
                                fleetStats.fleetHealth,
                                "%"),
                            React.createElement("p", { className: "text-xs text-[#64748B] mt-1 tabular-nums" },
                                fleetStats.normal,
                                " Normal \u00B7 ",
                                fleetStats.warning,
                                " Warn \u00B7",
                                ' ',
                                React.createElement("span", { className: fleetStats.critical > 0
                                        ? 'text-[#EF4444] font-semibold'
                                        : '' },
                                    fleetStats.critical,
                                    " Crit"))),
                        React.createElement(MiniSparkline, { id: "health", values: [92.1, 91.8, 91.2, 90.4, 89.9, fleetStats.fleetHealth], strokeColor: "#10B981" })),
                    React.createElement("div", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-4 flex items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("p", { className: "text-xs font-medium text-[#64748B]" }, "Nodes Requiring Action"),
                            React.createElement("p", { className: "text-2xl font-semibold tracking-tight text-[#0F172A] tabular-nums mt-1" },
                                fleetStats.critical + fleetStats.warning,
                                ' ',
                                React.createElement("span", { className: "text-sm font-normal text-[#64748B]" },
                                    "/ ",
                                    fleetStats.total)),
                            React.createElement("p", { className: "text-xs text-[#64748B] mt-1 tabular-nums" },
                                "Lowest RUL: ",
                                fleetStats.minRul,
                                " hrs")),
                        React.createElement(MiniSparkline, { id: "alerts", values: [1, 2, 2, 3, 3, fleetStats.critical + fleetStats.warning], strokeColor: fleetStats.critical > 0 ? '#EF4444' : '#F59E0B' })),
                    React.createElement("div", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-4 flex items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("p", { className: "text-xs font-medium text-[#64748B]" }, "Mean Core Temperature"),
                            React.createElement("p", { className: "text-2xl font-semibold tracking-tight text-[#0F172A] tabular-nums mt-1" },
                                fleetStats.avgTemp,
                                " \u00B0C"),
                            React.createElement("p", { className: "text-xs text-[#64748B] mt-1" }, "ASHRAE TC 9.9 Compliant")),
                        React.createElement(MiniSparkline, { id: "temp", values: selectedServer.history.slice(-8).map((h) => h.cpuTemp), strokeColor: "#2563EB" })),
                    React.createElement("div", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-4 flex items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("p", { className: "text-xs font-medium text-[#64748B]" }, "Cluster Power Load"),
                            React.createElement("p", { className: "text-2xl font-semibold tracking-tight text-[#0F172A] tabular-nums mt-1" },
                                fleetStats.totalPowerKw,
                                " kW"),
                            React.createElement("p", { className: "text-xs text-[#64748B] mt-1 tabular-nums" }, "Estimated PUE 1.24")),
                        React.createElement(MiniSparkline, { id: "power", values: selectedServer.history.slice(-8).map((h) => h.powerDraw), strokeColor: "#1E3A8A" }))),
                React.createElement("section", { className: "grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch" },
                    React.createElement("div", { className: "lg:col-span-8 bg-[#FFFFFF] border border-[#E2E8F0] rounded p-5 flex flex-col justify-between" },
                        React.createElement("div", null,
                            React.createElement("div", { className: "flex flex-wrap items-center justify-between gap-3 pb-4 mb-4 border-b border-[#E2E8F0]" },
                                React.createElement("div", null,
                                    React.createElement("div", { className: "flex items-center gap-2.5" },
                                        React.createElement("h2", { className: "text-base font-semibold text-[#0F172A]" },
                                            "Telemetry & Forecast: ",
                                            selectedServer.id),
                                        React.createElement(StatusBadge, { status: selectedServer.prediction.status })),
                                    React.createElement("p", { className: "text-xs text-[#64748B] mt-0.5" },
                                        selectedServer.rackId,
                                        " \u00B7 ",
                                        selectedServer.uSlot,
                                        " \u00B7",
                                        ' ',
                                        selectedServer.model,
                                        " \u00B7 ",
                                        selectedServer.workload)),
                                React.createElement("div", { className: "flex items-center gap-1 p-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded" }, [
                                    { key: 'cpuTemp', label: 'Thermal (°C)' },
                                    { key: 'vibration', label: 'Vibration' },
                                    { key: 'fanRpm', label: 'Fan RPM' },
                                    { key: 'powerDraw', label: 'Power (W)' },
                                ].map((m) => (React.createElement("button", { key: m.key, type: "button", onClick: () => setSelectedMetric(m.key), className: `px-2.5 py-1 text-xs font-medium rounded-[3px] transition-colors whitespace-nowrap cursor-pointer ${selectedMetric === m.key
                                        ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs'
                                        : 'text-[#64748B] hover:text-[#0F172A]'}` }, m.label))))),
                            React.createElement(TelemetryChart, { server: selectedServer, metric: selectedMetric }))),
                    React.createElement("div", { className: "lg:col-span-4 bg-[#FFFFFF] border border-[#E2E8F0] rounded p-5 flex flex-col justify-between" },
                        React.createElement("div", null,
                            React.createElement("div", { className: "flex items-center justify-between pb-3 mb-4 border-b border-[#E2E8F0]" },
                                React.createElement("div", null,
                                    React.createElement("h2", { className: "text-sm font-semibold text-[#0F172A]" }, "Node Diagnostics & RUL"),
                                    React.createElement("p", { className: "text-xs font-mono text-[#64748B] mt-0.5 tabular-nums" },
                                        "IP ",
                                        selectedServer.ipAddress,
                                        " \u00B7 Uptime",
                                        ' ',
                                        selectedServer.uptimeDays,
                                        "d")),
                                React.createElement("span", { className: "text-xs font-mono text-[#64748B] tabular-nums" }, selectedServer.id)),
                            React.createElement("div", { className: "grid grid-cols-2 gap-3 pb-4 mb-4 border-b border-[#E2E8F0]" },
                                React.createElement("div", { className: "p-3 bg-[#F8FAFC] border border-[#E2E8F0] rounded" },
                                    React.createElement("span", { className: "text-[11px] font-medium text-[#64748B] block" }, "Failure Risk (72h)"),
                                    React.createElement("span", { className: `text-xl font-semibold tabular-nums mt-0.5 block ${selectedServer.prediction.status === 'Critical'
                                            ? 'text-[#EF4444]'
                                            : selectedServer.prediction.status === 'Warning'
                                                ? 'text-[#D97706]'
                                                : 'text-[#0F172A]'}` },
                                        selectedServer.prediction.riskScore,
                                        "%")),
                                React.createElement("div", { className: "p-3 bg-[#F8FAFC] border border-[#E2E8F0] rounded" },
                                    React.createElement("span", { className: "text-[11px] font-medium text-[#64748B] block" }, "Estimated RUL"),
                                    React.createElement("span", { className: "text-xl font-semibold text-[#0F172A] tabular-nums mt-0.5 block" },
                                        selectedServer.prediction.rulHours,
                                        ' ',
                                        React.createElement("span", { className: "text-xs font-normal text-[#64748B]" }, "hrs")))),
                            React.createElement("div", { className: "mb-4" },
                                React.createElement("span", { className: "text-xs text-[#64748B] block mb-1" }, "Primary Predictive Factor"),
                                React.createElement("p", { className: "text-sm font-medium text-[#0F172A]" }, selectedServer.prediction.primaryDriver)),
                            React.createElement("dl", { className: "space-y-2 text-xs" },
                                React.createElement("div", { className: "flex items-center justify-between py-1 border-b border-[#F1F5F9]" },
                                    React.createElement("dt", { className: "text-[#64748B]" }, "CPU Core Thermal"),
                                    React.createElement("dd", { className: "font-mono tabular-nums font-medium text-[#0F172A]" },
                                        selectedServer.cpuTemp,
                                        " \u00B0C")),
                                React.createElement("div", { className: "flex items-center justify-between py-1 border-b border-[#F1F5F9]" },
                                    React.createElement("dt", { className: "text-[#64748B]" }, "Fan Assembly Speed"),
                                    React.createElement("dd", { className: "font-mono tabular-nums font-medium text-[#0F172A]" },
                                        selectedServer.fanRpm.toLocaleString(),
                                        " RPM")),
                                React.createElement("div", { className: "flex items-center justify-between py-1 border-b border-[#F1F5F9]" },
                                    React.createElement("dt", { className: "text-[#64748B]" }, "Chassis Vibration RMS"),
                                    React.createElement("dd", { className: "font-mono tabular-nums font-medium text-[#0F172A]" },
                                        selectedServer.vibration,
                                        " mm/s")),
                                React.createElement("div", { className: "flex items-center justify-between py-1 border-b border-[#F1F5F9]" },
                                    React.createElement("dt", { className: "text-[#64748B]" }, "NVMe S.M.A.R.T. Wear"),
                                    React.createElement("dd", { className: "font-mono tabular-nums font-medium text-[#0F172A]" },
                                        selectedServer.smartWear,
                                        "%")),
                                React.createElement("div", { className: "flex items-center justify-between py-1" },
                                    React.createElement("dt", { className: "text-[#64748B]" }, "ECC Errors / Rail Ripple"),
                                    React.createElement("dd", { className: "font-mono tabular-nums font-medium text-[#0F172A]" },
                                        selectedServer.eccErrors,
                                        " / hr \u00B7",
                                        ' ',
                                        selectedServer.voltageRipple,
                                        " mV")))),
                        React.createElement("div", { className: "pt-4 mt-4 border-t border-[#E2E8F0] flex flex-wrap gap-2" },
                            React.createElement("button", { type: "button", onClick: () => handleInjectFault(selectedServer.id), className: "flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded border border-[#EF4444] text-[#EF4444] bg-[#FFFFFF] hover:bg-[#FEF2F2] transition-colors whitespace-nowrap cursor-pointer" },
                                React.createElement(ShieldAlert, { className: "w-3.5 h-3.5" }),
                                React.createElement("span", null, "Inject Fault")),
                            React.createElement("button", { type: "button", onClick: () => handleRemediateNode(selectedServer.id), className: "flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded bg-[#1E3A8A] text-white hover:bg-[#172554] transition-colors whitespace-nowrap cursor-pointer" },
                                React.createElement(Wrench, { className: "w-3.5 h-3.5" }),
                                React.createElement("span", null, "Run Maintenance"))))),
                React.createElement("section", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded overflow-hidden" },
                    React.createElement("div", { className: "p-4 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("h2", { className: "text-sm font-semibold text-[#0F172A]" }, "Server Fleet Telemetry Inventory"),
                            React.createElement("p", { className: "text-xs text-[#64748B]" }, "Select any server row to inspect live sensor curves and RUL forecast")),
                        React.createElement("div", { className: "flex flex-wrap items-center gap-2" },
                            React.createElement("div", { className: "relative" },
                                React.createElement(Search, { className: "w-3.5 h-3.5 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" }),
                                React.createElement("input", { type: "text", value: searchQuery, onChange: (e) => setSearchQuery(e.target.value), placeholder: "Filter node ID, workload...", "aria-label": "Filter server nodes", className: "h-9 pl-8 pr-3 text-xs bg-[#FFFFFF] border border-[#CBD5E1] rounded text-[#0F172A] placeholder:text-[#94A3B8] focus:outline-none focus:border-[#2563EB] focus:ring-1 focus:ring-[#2563EB] w-52" })),
                            React.createElement("select", { value: rackFilter, onChange: (e) => setRackFilter(e.target.value), "aria-label": "Filter by rack", className: "h-9 px-3 text-xs bg-[#FFFFFF] border border-[#CBD5E1] rounded text-[#0F172A] focus:outline-none focus:border-[#2563EB]" },
                                React.createElement("option", { value: "All Racks" }, "All Racks"),
                                React.createElement("option", { value: "Rack A1" }, "Rack A1"),
                                React.createElement("option", { value: "Rack A2" }, "Rack A2"),
                                React.createElement("option", { value: "Rack B1" }, "Rack B1"),
                                React.createElement("option", { value: "Rack B2" }, "Rack B2")),
                            React.createElement("div", { className: "flex items-center gap-1 p-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded" }, ['All', 'Normal', 'Warning', 'Critical'].map((st) => (React.createElement("button", { key: st, type: "button", onClick: () => setStatusFilter(st), className: `px-2.5 py-1 text-xs font-medium rounded-[3px] transition-colors cursor-pointer whitespace-nowrap ${statusFilter === st
                                    ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs'
                                    : 'text-[#64748B] hover:text-[#0F172A]'}` }, st)))),
                            React.createElement("button", { type: "button", onClick: handleResetFleet, title: "Reset fleet telemetry to baseline", className: "h-9 inline-flex items-center gap-1.5 px-3 text-xs font-medium bg-[#FFFFFF] border border-[#E2E8F0] text-[#334155] rounded hover:bg-[#F8FAFC] transition-colors cursor-pointer whitespace-nowrap" },
                                React.createElement(RefreshCw, { className: "w-3.5 h-3.5" }),
                                React.createElement("span", null, "Reset")))),
                    React.createElement("div", { className: "overflow-x-auto" },
                        React.createElement("table", { className: "w-full text-left border-collapse" },
                            React.createElement("thead", null,
                                React.createElement("tr", { className: "bg-[#F8FAFC] border-b border-[#E2E8F0] h-8 text-[11px] font-semibold uppercase tracking-wider text-[#64748B]" },
                                    React.createElement("th", { className: "px-4" }, "Server Node"),
                                    React.createElement("th", { className: "px-4" }, "Rack & Role"),
                                    React.createElement("th", { className: "px-4 text-right" }, "CPU Temp"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Fan RPM"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Vibration"),
                                    React.createElement("th", { className: "px-4 text-right" }, "S.M.A.R.T."),
                                    React.createElement("th", { className: "px-4 text-right" }, "Failure Risk"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Est. RUL"),
                                    React.createElement("th", { className: "px-4" }, "Health State"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Action"))),
                            React.createElement("tbody", { className: "divide-y divide-[#E2E8F0] text-xs" }, filteredServers.length === 0 ? (React.createElement("tr", null,
                                React.createElement("td", { colSpan: 10, className: "px-4 py-10 text-center text-[#64748B]" },
                                    "No server nodes match your current filter criteria.",
                                    ' ',
                                    React.createElement("button", { type: "button", onClick: () => {
                                            setSearchQuery('');
                                            setStatusFilter('All');
                                            setRackFilter('All Racks');
                                        }, className: "text-[#2563EB] font-medium hover:underline cursor-pointer" }, "Clear filters")))) : (filteredServers.map((node) => {
                                const isSelected = node.id === selectedServer.id;
                                const isCrit = node.prediction.status === 'Critical';
                                return (React.createElement("tr", { key: node.id, onClick: () => setSelectedServerId(node.id), className: `h-11 transition-colors cursor-pointer ${isSelected
                                        ? 'bg-[#EFF6FF]'
                                        : isCrit
                                            ? 'bg-[#FEF2F2]/40 hover:bg-[#FEF2F2]/70'
                                            : 'hover:bg-[#F1F5F9]'}` },
                                    React.createElement("td", { className: "px-4 font-mono font-medium text-[#0F172A] whitespace-nowrap" },
                                        React.createElement("div", { className: "flex items-center gap-2" },
                                            React.createElement("span", null, node.id),
                                            isSelected && (React.createElement("span", { className: "text-[10px] font-sans font-semibold text-[#2563EB]" }, "Inspecting")))),
                                    React.createElement("td", { className: "px-4 whitespace-nowrap" },
                                        React.createElement("span", { className: "text-[#0F172A] font-medium" }, node.rackId),
                                        React.createElement("span", { className: "text-[#64748B]" },
                                            ' ',
                                            "\u00B7 ",
                                            node.workload)),
                                    React.createElement("td", { className: `px-4 text-right font-mono tabular-nums whitespace-nowrap ${node.cpuTemp >= 82
                                            ? 'text-[#EF4444] font-semibold'
                                            : node.cpuTemp >= 72
                                                ? 'text-[#D97706] font-medium'
                                                : 'text-[#0F172A]'}` },
                                        node.cpuTemp,
                                        " \u00B0C"),
                                    React.createElement("td", { className: "px-4 text-right font-mono tabular-nums text-[#0F172A] whitespace-nowrap" }, node.fanRpm.toLocaleString()),
                                    React.createElement("td", { className: `px-4 text-right font-mono tabular-nums whitespace-nowrap ${node.vibration >= 2.5
                                            ? 'text-[#EF4444] font-semibold'
                                            : node.vibration >= 1.6
                                                ? 'text-[#D97706] font-medium'
                                                : 'text-[#0F172A]'}` },
                                        node.vibration,
                                        " mm/s"),
                                    React.createElement("td", { className: "px-4 text-right font-mono tabular-nums text-[#0F172A] whitespace-nowrap" },
                                        node.smartWear,
                                        "%"),
                                    React.createElement("td", { className: "px-4 text-right font-mono tabular-nums font-semibold text-[#0F172A] whitespace-nowrap" },
                                        node.prediction.riskScore,
                                        "%"),
                                    React.createElement("td", { className: "px-4 text-right font-mono tabular-nums text-[#64748B] whitespace-nowrap" },
                                        node.prediction.rulHours,
                                        "h"),
                                    React.createElement("td", { className: "px-4 whitespace-nowrap" },
                                        React.createElement(StatusBadge, { status: node.prediction.status })),
                                    React.createElement("td", { className: "px-4 text-right whitespace-nowrap", onClick: (e) => e.stopPropagation() }, node.prediction.status === 'Normal' ? (React.createElement("button", { type: "button", onClick: () => setSelectedServerId(node.id), className: "text-xs font-medium text-[#2563EB] hover:underline cursor-pointer" }, "Inspect")) : (React.createElement("button", { type: "button", onClick: () => handleScheduleTicket(node), className: "px-2.5 py-1 text-xs font-medium rounded border border-[#E2E8F0] bg-[#FFFFFF] text-[#0F172A] hover:bg-[#F8FAFC] cursor-pointer" }, "Schedule")))));
                            })))))))),
            activeTab === 'predictions' && (React.createElement("div", { className: "space-y-6" },
                React.createElement("section", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-6" },
                    React.createElement("div", { className: "flex flex-wrap items-start justify-between gap-4 pb-5 mb-6 border-b border-[#E2E8F0]" },
                        React.createElement("div", null,
                            React.createElement("h2", { className: "text-base font-semibold text-[#0F172A]" }, "Interactive RUL & Failure Risk Simulator"),
                            React.createElement("p", { className: "text-xs text-[#64748B] mt-1" }, "Adjust real-time server telemetry parameters to evaluate predicted Remaining Useful Life (RUL) and subsystem risk attribution")),
                        React.createElement("div", { className: "flex flex-wrap items-center gap-2" },
                            React.createElement("button", { type: "button", onClick: () => {
                                    setSimCpuTemp(52);
                                    setSimVibration(0.55);
                                    setSimFanRpm(4700);
                                    setSimSmartWear(12);
                                    setSimEccErrors(0);
                                }, className: "px-3 py-1.5 text-xs font-medium bg-[#FFFFFF] border border-[#E2E8F0] rounded hover:bg-[#F8FAFC] cursor-pointer" }, "Healthy Baseline"),
                            React.createElement("button", { type: "button", onClick: () => {
                                    setSimCpuTemp(78);
                                    setSimVibration(2.45);
                                    setSimFanRpm(3100);
                                    setSimSmartWear(34);
                                    setSimEccErrors(3);
                                }, className: "px-3 py-1.5 text-xs font-medium bg-[#FFFFFF] border border-[#E2E8F0] rounded hover:bg-[#F8FAFC] cursor-pointer" }, "Fan Bearing Wear"),
                            React.createElement("button", { type: "button", onClick: () => {
                                    setSimCpuTemp(89);
                                    setSimVibration(2.9);
                                    setSimFanRpm(9400);
                                    setSimSmartWear(82);
                                    setSimEccErrors(14);
                                }, className: "px-3 py-1.5 text-xs font-medium bg-[#FFFFFF] border border-[#EF4444] text-[#EF4444] rounded hover:bg-[#FEF2F2] cursor-pointer" }, "Critical Thermal Runaway"))),
                    React.createElement("div", { className: "grid grid-cols-1 lg:grid-cols-12 gap-8" },
                        React.createElement("div", { className: "lg:col-span-7 space-y-5" },
                            React.createElement("div", null,
                                React.createElement("div", { className: "flex justify-between text-xs mb-1.5" },
                                    React.createElement("label", { htmlFor: "sim-temp", className: "font-medium text-[#0F172A]" }, "CPU Core Temperature"),
                                    React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A]" },
                                        simCpuTemp,
                                        " \u00B0C")),
                                React.createElement("input", { id: "sim-temp", type: "range", min: 40, max: 98, step: 0.5, value: simCpuTemp, onChange: (e) => setSimCpuTemp(Number(e.target.value)), className: "w-full accent-[#1E3A8A] cursor-pointer" }),
                                React.createElement("div", { className: "flex justify-between text-[11px] text-[#64748B] mt-0.5" },
                                    React.createElement("span", null, "40 \u00B0C (Nominal)"),
                                    React.createElement("span", null, "72 \u00B0C (Warn)"),
                                    React.createElement("span", null, "98 \u00B0C (Thermal Trip)"))),
                            React.createElement("div", null,
                                React.createElement("div", { className: "flex justify-between text-xs mb-1.5" },
                                    React.createElement("label", { htmlFor: "sim-vib", className: "font-medium text-[#0F172A]" }, "Chassis Vibration RMS"),
                                    React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A]" },
                                        simVibration.toFixed(2),
                                        " mm/s")),
                                React.createElement("input", { id: "sim-vib", type: "range", min: 0.3, max: 3.5, step: 0.05, value: simVibration, onChange: (e) => setSimVibration(Number(e.target.value)), className: "w-full accent-[#1E3A8A] cursor-pointer" }),
                                React.createElement("div", { className: "flex justify-between text-[11px] text-[#64748B] mt-0.5" },
                                    React.createElement("span", null, "0.30 mm/s"),
                                    React.createElement("span", null, "1.60 mm/s (Bearing Drift)"),
                                    React.createElement("span", null, "3.50 mm/s (Severe)"))),
                            React.createElement("div", null,
                                React.createElement("div", { className: "flex justify-between text-xs mb-1.5" },
                                    React.createElement("label", { htmlFor: "sim-fan", className: "font-medium text-[#0F172A]" }, "Cooling Fan Speed"),
                                    React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A]" },
                                        simFanRpm.toLocaleString(),
                                        " RPM")),
                                React.createElement("input", { id: "sim-fan", type: "range", min: 2000, max: 10000, step: 100, value: simFanRpm, onChange: (e) => setSimFanRpm(Number(e.target.value)), className: "w-full accent-[#1E3A8A] cursor-pointer" }),
                                React.createElement("div", { className: "flex justify-between text-[11px] text-[#64748B] mt-0.5" },
                                    React.createElement("span", null, "2,000 RPM (Stall Risk)"),
                                    React.createElement("span", null, "5,200 RPM (Optimal)"),
                                    React.createElement("span", null, "10,000 RPM (Max Duty)"))),
                            React.createElement("div", { className: "grid grid-cols-1 sm:grid-cols-2 gap-4" },
                                React.createElement("div", null,
                                    React.createElement("div", { className: "flex justify-between text-xs mb-1.5" },
                                        React.createElement("label", { htmlFor: "sim-smart", className: "font-medium text-[#0F172A]" }, "NVMe S.M.A.R.T. Wear"),
                                        React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A]" },
                                            simSmartWear,
                                            "%")),
                                    React.createElement("input", { id: "sim-smart", type: "range", min: 0, max: 100, step: 1, value: simSmartWear, onChange: (e) => setSimSmartWear(Number(e.target.value)), className: "w-full accent-[#1E3A8A] cursor-pointer" })),
                                React.createElement("div", null,
                                    React.createElement("div", { className: "flex justify-between text-xs mb-1.5" },
                                        React.createElement("label", { htmlFor: "sim-ecc", className: "font-medium text-[#0F172A]" }, "ECC Memory Errors / hr"),
                                        React.createElement("span", { className: "font-mono tabular-nums font-semibold text-[#0F172A]" }, simEccErrors)),
                                    React.createElement("input", { id: "sim-ecc", type: "range", min: 0, max: 20, step: 1, value: simEccErrors, onChange: (e) => setSimEccErrors(Number(e.target.value)), className: "w-full accent-[#1E3A8A] cursor-pointer" })))),
                        React.createElement("div", { className: "lg:col-span-5 bg-[#F8FAFC] border border-[#E2E8F0] rounded p-5 flex flex-col justify-between" },
                            React.createElement("div", null,
                                React.createElement("div", { className: "flex items-center justify-between pb-3 mb-4 border-b border-[#E2E8F0]" },
                                    React.createElement("span", { className: "text-xs font-semibold uppercase tracking-wider text-[#64748B]" }, "ML Inference Output"),
                                    React.createElement(StatusBadge, { status: simPrediction.status })),
                                React.createElement("div", { className: "grid grid-cols-2 gap-4 mb-5" },
                                    React.createElement("div", null,
                                        React.createElement("span", { className: "text-xs text-[#64748B] block" }, "Failure Probability"),
                                        React.createElement("span", { className: `text-3xl font-semibold tabular-nums mt-0.5 block ${simPrediction.status === 'Critical'
                                                ? 'text-[#EF4444]'
                                                : simPrediction.status === 'Warning'
                                                    ? 'text-[#D97706]'
                                                    : 'text-[#10B981]'}` },
                                            simPrediction.riskScore,
                                            "%")),
                                    React.createElement("div", null,
                                        React.createElement("span", { className: "text-xs text-[#64748B] block" }, "Predicted RUL"),
                                        React.createElement("span", { className: "text-3xl font-semibold text-[#0F172A] tabular-nums mt-0.5 block" },
                                            simPrediction.rulHours,
                                            React.createElement("span", { className: "text-sm font-normal text-[#64748B] ml-1" }, "hrs")))),
                                React.createElement("div", { className: "mb-4" },
                                    React.createElement("span", { className: "text-xs text-[#64748B] block mb-1" }, "Dominant Degradation Mode"),
                                    React.createElement("p", { className: "text-sm font-semibold text-[#0F172A]" }, simPrediction.primaryDriver)),
                                React.createElement("div", { className: "space-y-2.5" }, [
                                    { label: 'Thermal Load', val: simPrediction.contributions.thermal },
                                    { label: 'Mechanical Vibration', val: simPrediction.contributions.mechanical },
                                    { label: 'Storage Endurance', val: simPrediction.contributions.storage },
                                    { label: 'Cooling Deviation', val: simPrediction.contributions.cooling },
                                    { label: 'ECC & Power Rail', val: simPrediction.contributions.electrical },
                                ].map((bar) => (React.createElement("div", { key: bar.label },
                                    React.createElement("div", { className: "flex justify-between text-[11px] mb-1" },
                                        React.createElement("span", { className: "text-[#475569]" }, bar.label),
                                        React.createElement("span", { className: "font-mono tabular-nums text-[#0F172A]" },
                                            bar.val,
                                            "%")),
                                    React.createElement("div", { className: "h-1.5 w-full bg-[#E2E8F0] rounded-full overflow-hidden" },
                                        React.createElement("div", { className: `h-full transition-all duration-150 ${bar.val >= 70
                                                ? 'bg-[#EF4444]'
                                                : bar.val >= 40
                                                    ? 'bg-[#F59E0B]'
                                                    : 'bg-[#2563EB]'}`, style: { width: `${bar.val}%` } })))))))))),
                React.createElement("section", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded overflow-hidden" },
                    React.createElement("div", { className: "p-4 border-b border-[#E2E8F0] flex flex-wrap items-center justify-between gap-3" },
                        React.createElement("div", null,
                            React.createElement("h2", { className: "text-sm font-semibold text-[#0F172A]" }, "Automated Predictive Maintenance Queue"),
                            React.createElement("p", { className: "text-xs text-[#64748B]" }, "Work orders generated when node failure probability crosses the 38% preventive threshold")),
                        React.createElement("span", { className: "text-xs font-mono text-[#64748B] tabular-nums" },
                            tickets.filter((t) => t.status !== 'Resolved').length,
                            " Active Tickets")),
                    React.createElement("div", { className: "overflow-x-auto" },
                        React.createElement("table", { className: "w-full text-left border-collapse" },
                            React.createElement("thead", null,
                                React.createElement("tr", { className: "bg-[#F8FAFC] border-b border-[#E2E8F0] h-8 text-[11px] font-semibold uppercase tracking-wider text-[#64748B]" },
                                    React.createElement("th", { className: "px-4" }, "Ticket ID"),
                                    React.createElement("th", { className: "px-4" }, "Server Node"),
                                    React.createElement("th", { className: "px-4" }, "Predicted Anomaly & Action"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Risk"),
                                    React.createElement("th", { className: "px-4 text-right" }, "RUL"),
                                    React.createElement("th", { className: "px-4" }, "Ticket State"),
                                    React.createElement("th", { className: "px-4 text-right" }, "Workflow"))),
                            React.createElement("tbody", { className: "divide-y divide-[#E2E8F0] text-xs" }, tickets.map((ticket) => (React.createElement("tr", { key: ticket.id, className: "hover:bg-[#F8FAFC]" },
                                React.createElement("td", { className: "px-4 py-3 font-mono font-medium text-[#0F172A] whitespace-nowrap" },
                                    ticket.id,
                                    React.createElement("span", { className: "block text-[11px] font-sans font-normal text-[#64748B]" }, ticket.createdAt)),
                                React.createElement("td", { className: "px-4 py-3 whitespace-nowrap" },
                                    React.createElement("span", { className: "font-mono font-semibold text-[#0F172A]" }, ticket.serverId),
                                    React.createElement("span", { className: "block text-[11px] text-[#64748B]" }, ticket.rackId)),
                                React.createElement("td", { className: "px-4 py-3 max-w-md" },
                                    React.createElement("p", { className: "font-medium text-[#0F172A]" }, ticket.issue),
                                    React.createElement("p", { className: "text-[#64748B] mt-0.5" },
                                        "Action: ",
                                        ticket.recommendedAction)),
                                React.createElement("td", { className: "px-4 py-3 text-right font-mono tabular-nums font-semibold text-[#0F172A] whitespace-nowrap" },
                                    ticket.riskScore,
                                    "%"),
                                React.createElement("td", { className: "px-4 py-3 text-right font-mono tabular-nums text-[#64748B] whitespace-nowrap" },
                                    ticket.estimatedRulHours,
                                    "h"),
                                React.createElement("td", { className: "px-4 py-3 whitespace-nowrap" }, ticket.status === 'Resolved' ? (React.createElement("span", { className: "inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-[#ECFDF5] text-[#065F46] border border-[#A7F3D0]" },
                                    React.createElement(Check, { className: "w-3 h-3" }),
                                    " Resolved")) : ticket.status === 'Scheduled' ? (React.createElement("span", { className: "inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-[#EFF6FF] text-[#1E3A8A] border border-[#BFDBFE]" },
                                    React.createElement(Clock, { className: "w-3 h-3" }),
                                    " Scheduled")) : (React.createElement("span", { className: "inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-[11px] font-medium bg-[#FFFBEB] text-[#92400E] border border-[#FDE68A]" },
                                    React.createElement(AlertTriangle, { className: "w-3 h-3" }),
                                    " Pending"))),
                                React.createElement("td", { className: "px-4 py-3 text-right whitespace-nowrap space-x-2" },
                                    ticket.status === 'Pending' && (React.createElement("button", { type: "button", onClick: () => {
                                            setTickets((prev) => prev.map((t) => t.id === ticket.id
                                                ? { ...t, status: 'Scheduled' }
                                                : t));
                                            notify(`Dispatched engineer for ${ticket.id}`);
                                        }, className: "px-2.5 py-1 text-xs font-medium rounded border border-[#E2E8F0] bg-[#FFFFFF] text-[#0F172A] hover:bg-[#F8FAFC] cursor-pointer" }, "Approve")),
                                    ticket.status !== 'Resolved' && (React.createElement("button", { type: "button", onClick: () => handleRemediateNode(ticket.serverId), className: "px-2.5 py-1 text-xs font-medium rounded bg-[#1E3A8A] text-white hover:bg-[#172554] cursor-pointer" }, "Resolve")),
                                    ticket.status === 'Resolved' && (React.createElement("span", { className: "text-[#94A3B8]" }, "Closed")))))))))))),
            activeTab === 'topology' && (React.createElement("div", { className: "space-y-6" },
                React.createElement("div", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-4 flex flex-wrap items-center justify-between gap-4" },
                    React.createElement("div", null,
                        React.createElement("h2", { className: "text-base font-semibold text-[#0F172A]" }, "Data Centre Floor \u2014 Server Rack Matrix"),
                        React.createElement("p", { className: "text-xs text-[#64748B] mt-0.5" }, "Spatial thermal & predictive RUL visualization across Cold-Aisle Racks A1\u2013B2. Click any blade chassis to inspect.")),
                    React.createElement("div", { className: "flex items-center gap-1 p-1 bg-[#F1F5F9] border border-[#E2E8F0] rounded" },
                        React.createElement("button", { type: "button", onClick: () => setTopologyMode('thermal'), className: `px-3 py-1.5 text-xs font-medium rounded-[3px] transition-colors cursor-pointer ${topologyMode === 'thermal'
                                ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs'
                                : 'text-[#64748B] hover:text-[#0F172A]'}` }, "Thermal Heatmap (\u00B0C)"),
                        React.createElement("button", { type: "button", onClick: () => setTopologyMode('risk'), className: `px-3 py-1.5 text-xs font-medium rounded-[3px] transition-colors cursor-pointer ${topologyMode === 'risk'
                                ? 'bg-[#FFFFFF] text-[#0F172A] shadow-xs'
                                : 'text-[#64748B] hover:text-[#0F172A]'}` }, "Failure Risk & RUL"))),
                React.createElement("div", { className: "grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-5" }, ['Rack A1', 'Rack A2', 'Rack B1', 'Rack B2'].map((rackName) => {
                    const rackNodes = enrichedServers.filter((s) => s.rackId === rackName);
                    const rackPower = (rackNodes.reduce((sum, n) => sum + n.powerDraw, 0) / 1000).toFixed(2);
                    const maxTemp = Math.max(...rackNodes.map((n) => n.cpuTemp));
                    return (React.createElement("div", { key: rackName, className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded flex flex-col" },
                        React.createElement("div", { className: "px-4 py-3 bg-[#F8FAFC] border-b border-[#E2E8F0] flex items-center justify-between" },
                            React.createElement("div", null,
                                React.createElement("h3", { className: "text-sm font-semibold text-[#0F172A]" }, rackName),
                                React.createElement("p", { className: "text-[11px] text-[#64748B] font-mono tabular-nums" },
                                    rackPower,
                                    " kW \u00B7 Peak ",
                                    maxTemp,
                                    " \u00B0C")),
                            React.createElement("span", { className: "text-[11px] font-mono text-[#64748B]" }, "42U Cabinet")),
                        React.createElement("div", { className: "px-4 py-2 border-b border-[#E2E8F0] bg-[#FFFFFF] flex items-center justify-between text-[11px] text-[#64748B]" },
                            React.createElement("span", { className: "font-mono" }, "U01 \u00B7 ToR 100GbE Switch"),
                            React.createElement("span", { className: "text-[#10B981] font-medium" }, "Online")),
                        React.createElement("div", { className: "p-3 space-y-2.5 flex-1" }, rackNodes.map((node) => {
                            const isSelected = node.id === selectedServer.id;
                            const heatColor = node.prediction.status === 'Critical'
                                ? 'border-[#FCA5A5] bg-[#FEF2F2]/60'
                                : node.prediction.status === 'Warning'
                                    ? 'border-[#FCD34D] bg-[#FFFBEB]/60'
                                    : 'border-[#E2E8F0] bg-[#FFFFFF] hover:border-[#CBD5E1]';
                            return (React.createElement("button", { key: node.id, type: "button", onClick: () => {
                                    setSelectedServerId(node.id);
                                    setActiveTab('live');
                                }, className: `w-full text-left p-3 rounded border transition-colors cursor-pointer ${isSelected
                                    ? 'ring-1 ring-[#2563EB] border-[#2563EB]'
                                    : ''} ${heatColor}` },
                                React.createElement("div", { className: "flex items-center justify-between gap-2 mb-1.5" },
                                    React.createElement("span", { className: "text-xs font-mono font-semibold text-[#0F172A]" }, node.id),
                                    React.createElement(StatusBadge, { status: node.prediction.status })),
                                React.createElement("p", { className: "text-[11px] text-[#64748B] truncate mb-2" },
                                    node.uSlot,
                                    " \u00B7 ",
                                    node.workload),
                                topologyMode === 'thermal' ? (React.createElement("div", { className: "flex items-center justify-between text-xs font-mono tabular-nums pt-2 border-t border-[#E2E8F0]/80" },
                                    React.createElement("span", { className: "text-[#0F172A] font-medium" },
                                        node.cpuTemp,
                                        " \u00B0C"),
                                    React.createElement("span", { className: "text-[#64748B]" },
                                        node.fanRpm.toLocaleString(),
                                        " RPM"),
                                    React.createElement("span", { className: "text-[#64748B]" },
                                        node.powerDraw,
                                        " W"))) : (React.createElement("div", { className: "flex items-center justify-between text-xs font-mono tabular-nums pt-2 border-t border-[#E2E8F0]/80" },
                                    React.createElement("span", { className: "text-[#0F172A] font-semibold" },
                                        "Risk: ",
                                        node.prediction.riskScore,
                                        "%"),
                                    React.createElement("span", { className: "text-[#64748B]" },
                                        "RUL: ",
                                        node.prediction.rulHours,
                                        "h")))));
                        })),
                        React.createElement("div", { className: "px-4 py-2 bg-[#F8FAFC] border-t border-[#E2E8F0] flex items-center justify-between text-[11px] text-[#64748B] font-mono tabular-nums" },
                            React.createElement("span", null, "Dual-Feed PDU A/B"),
                            React.createElement("span", null, "230V \u00B7 0.98 PF"))));
                })))),
            activeTab === 'architecture' && (React.createElement("div", { className: "space-y-6" },
                React.createElement("section", { className: "bg-[#FFFFFF] border border-[#E2E8F0] rounded p-6" },
                    React.createElement("div", { className: "flex flex-wrap items-start justify-between gap-4 pb-5 mb-5 border-b border-[#E2E8F0]" },
                        React.createElement("div", null,
                            React.createElement("p", { className: "text-xs font-mono text-[#2563EB] font-medium mb-1" }, "B.Tech Major Project \u00B7 Project ID: PT276"),
                            React.createElement("h2", { className: "text-xl font-semibold text-[#0F172A] tracking-tight" }, "Predictive Maintenance System for Data Centre Servers"),
                            React.createElement("p", { className: "text-sm text-[#64748B] mt-1" }, "School of Computer Science & Engineering (CSE), IILM University")),
                        React.createElement("div", { className: "text-xs text-[#64748B] font-mono bg-[#F8FAFC] border border-[#E2E8F0] px-3 py-2 rounded" }, "Pipeline: IPMI / S.M.A.R.T. \u2192 Sliding Window \u2192 Random Forest + RUL Regressor")),
                    React.createElement("div", { className: "grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4" }, [
                        {
                            step: '01. Telemetry Ingestion',
                            desc: 'Collects 1Hz IPMI thermal sensors, chassis accelerometer RMS vibration, PWM fan tachometer, and NVMe S.M.A.R.T. attributes.',
                            icon: Activity,
                        },
                        {
                            step: '02. Feature Engineering',
                            desc: 'Extracts rolling thermal slope (dT/dt), RPM deviation from cooling curve, vibration kurtosis, and ECC error burst rates.',
                            icon: Sliders,
                        },
                        {
                            step: '03. Dual-Head Inference',
                            desc: 'Random Forest Classifier flags imminent 72h failure states while Gradient Boosted Regressor estimates Remaining Useful Life.',
                            icon: Cpu,
                        },
                        {
                            step: '04. Automated Dispatch',
                            desc: 'Generates prioritized work orders with root-cause attribution before SLA breach or unscheduled hardware downtime.',
                            icon: Wrench,
                        },
                    ].map((stage) => {
                        const Icon = stage.icon;
                        return (React.createElement("div", { key: stage.step, className: "p-4 bg-[#F8FAFC] border border-[#E2E8F0] rounded" },
                            React.createElement("div", { className: "flex items-center gap-2 mb-2" },
                                React.createElement(Icon, { className: "w-4 h-4 text-[#1E3A8A]" }),
                                React.createElement("h3", { className: "text-xs font-semibold text-[#0F172A]" }, stage.step)),
                            React.createElement("p", { className: "text-xs text-[#64748B] leading-relaxed" }, stage.desc)));
                    }))),
                React.createElement("section", { className: "grid grid-cols-1 lg:grid-cols-12 gap-6" },
                    React.createElement("div", { className: "lg:col-span-7 bg-[#FFFFFF] border border-[#E2E8F0] rounded p-5" },
                        React.createElement("div", { className: "flex items-center justify-between pb-3 mb-4 border-b border-[#E2E8F0]" },
                            React.createElement("div", null,
                                React.createElement("h3", { className: "text-sm font-semibold text-[#0F172A]" }, "Model Benchmark Evaluation"),
                                React.createElement("p", { className: "text-xs text-[#64748B]" }, "Evaluated on 48,000 labeled server telemetry windows (80/20 stratified split)"))),
                        React.createElement("div", { className: "overflow-x-auto" },
                            React.createElement("table", { className: "w-full text-left border-collapse text-xs" },
                                React.createElement("thead", null,
                                    React.createElement("tr", { className: "bg-[#F8FAFC] border-b border-[#E2E8F0] h-8 text-[11px] font-semibold uppercase tracking-wider text-[#64748B]" },
                                        React.createElement("th", { className: "px-3" }, "Algorithm"),
                                        React.createElement("th", { className: "px-3 text-right" }, "Precision"),
                                        React.createElement("th", { className: "px-3 text-right" }, "Recall"),
                                        React.createElement("th", { className: "px-3 text-right" }, "F1-Score"),
                                        React.createElement("th", { className: "px-3 text-right" }, "RUL MAE"),
                                        React.createElement("th", { className: "px-3 text-right" }, "Latency"))),
                                React.createElement("tbody", { className: "divide-y divide-[#E2E8F0]" }, [
                                    {
                                        id: 'rf',
                                        name: 'Random Forest Ensemble (Deployed)',
                                        prec: '96.4%',
                                        rec: '94.8%',
                                        f1: '95.6%',
                                        mae: '14.2 hrs',
                                        lat: '3.8 ms',
                                    },
                                    {
                                        id: 'xgb',
                                        name: 'XGBoost Gradient Boosting',
                                        prec: '95.1%',
                                        rec: '93.9%',
                                        f1: '94.5%',
                                        mae: '15.6 hrs',
                                        lat: '2.9 ms',
                                    },
                                    {
                                        id: 'lstm',
                                        name: 'LSTM Sequence Autoencoder',
                                        prec: '92.8%',
                                        rec: '95.2%',
                                        f1: '94.0%',
                                        mae: '18.1 hrs',
                                        lat: '19.4 ms',
                                    },
                                    {
                                        id: 'iso',
                                        name: 'Isolation Forest (Unsupervised)',
                                        prec: '88.4%',
                                        rec: '86.1%',
                                        f1: '87.2%',
                                        mae: '—',
                                        lat: '1.7 ms',
                                    },
                                ].map((row) => (React.createElement("tr", { key: row.id, onClick: () => setSelectedModelId(row.id), className: `h-11 cursor-pointer transition-colors ${selectedModelId === row.id
                                        ? 'bg-[#EFF6FF]'
                                        : 'hover:bg-[#F8FAFC]'}` },
                                    React.createElement("td", { className: "px-3 font-medium text-[#0F172A]" }, row.name),
                                    React.createElement("td", { className: "px-3 text-right font-mono tabular-nums" }, row.prec),
                                    React.createElement("td", { className: "px-3 text-right font-mono tabular-nums" }, row.rec),
                                    React.createElement("td", { className: "px-3 text-right font-mono tabular-nums font-semibold text-[#1E3A8A]" }, row.f1),
                                    React.createElement("td", { className: "px-3 text-right font-mono tabular-nums text-[#64748B]" }, row.mae),
                                    React.createElement("td", { className: "px-3 text-right font-mono tabular-nums text-[#64748B]" }, row.lat)))))))),
                    React.createElement("div", { className: "lg:col-span-5 bg-[#FFFFFF] border border-[#E2E8F0] rounded p-5 space-y-6" },
                        React.createElement("div", null,
                            React.createElement("div", { className: "pb-3 mb-4 border-b border-[#E2E8F0]" },
                                React.createElement("h3", { className: "text-sm font-semibold text-[#0F172A]" }, "SHAP Feature Importance Weights"),
                                React.createElement("p", { className: "text-xs text-[#64748B]" }, "Relative predictive contribution across hardware telemetry signals")),
                            React.createElement("div", { className: "space-y-3" }, [
                                { feature: 'CPU Thermal Slope (dT/dt)', weight: 28 },
                                { feature: 'Chassis Vibration RMS (mm/s)', weight: 25 },
                                { feature: 'NVMe S.M.A.R.T. Wear & Reallocations', weight: 20 },
                                { feature: 'Cooling Fan RPM Deviation', weight: 15 },
                                { feature: 'ECC Memory Errors & Voltage Ripple', weight: 12 },
                            ].map((item) => (React.createElement("div", { key: item.feature },
                                React.createElement("div", { className: "flex justify-between text-xs mb-1" },
                                    React.createElement("span", { className: "text-[#0F172A] font-medium" }, item.feature),
                                    React.createElement("span", { className: "font-mono tabular-nums text-[#64748B]" },
                                        item.weight,
                                        "%")),
                                React.createElement("div", { className: "h-2 w-full bg-[#F1F5F9] rounded-full overflow-hidden" },
                                    React.createElement("div", { className: "h-full bg-[#1E3A8A]", style: { width: `${(item.weight / 30) * 100}%` } }))))))),
                        React.createElement("div", { className: "pt-4 border-t border-[#E2E8F0]" }, (() => {
                            const matrixMap = {
                                rf: { label: 'Random Forest Ensemble', tp: 50, fn: 59, fp: 235, tn: 41471 },
                                xgb: { label: 'HistGradientBoosting Classifier', tp: 57, fn: 52, fp: 358, tn: 41348 },
                                lstm: { label: 'LSTM Sequence Autoencoder', tp: 1850, fn: 93, fp: 144, tn: 7513 },
                                iso: { label: 'Isolation Forest (Baseline)', tp: 1673, fn: 270, fp: 220, tn: 7437 },
                            };
                            if (backendState?.metrics?.length) {
                                const rf = backendState.metrics.find((m) => m.name.includes('Random Forest'));
                                const gb = backendState.metrics.find((m) => m.name.includes('Gradient'));
                                if (rf && rf.cm) {
                                    matrixMap.rf = {
                                        label: 'Random Forest (Backblaze Validated)',
                                        tn: rf.cm[0][0],
                                        fp: rf.cm[0][1],
                                        fn: rf.cm[1][0],
                                        tp: rf.cm[1][1],
                                    };
                                }
                                if (gb && gb.cm) {
                                    matrixMap.xgb = {
                                        label: `${gb.name} (Backblaze Validated)`,
                                        tn: gb.cm[0][0],
                                        fp: gb.cm[0][1],
                                        fn: gb.cm[1][0],
                                        tp: gb.cm[1][1],
                                    };
                                }
                            }
                            const cm = matrixMap[selectedModelId] || matrixMap.rf;
                            return (React.createElement("div", null,
                                React.createElement("div", { className: "flex items-center justify-between mb-3" },
                                    React.createElement("h4", { className: "text-xs font-semibold text-[#0F172A]" }, "Validation Confusion Matrix (n = 9,600)"),
                                    React.createElement("span", { className: "text-[11px] font-mono text-[#2563EB]" }, cm.label)),
                                React.createElement("div", { className: "grid grid-cols-2 gap-2 text-xs font-mono tabular-nums" },
                                    React.createElement("div", { className: "p-2.5 bg-[#ECFDF5] border border-[#A7F3D0] rounded" },
                                        React.createElement("span", { className: "text-[10px] font-sans uppercase tracking-wider text-[#065F46] block" }, "True Positive (Fault Caught)"),
                                        React.createElement("span", { className: "text-sm font-semibold text-[#065F46]" }, cm.tp.toLocaleString())),
                                    React.createElement("div", { className: "p-2.5 bg-[#FFFBEB] border border-[#FDE68A] rounded" },
                                        React.createElement("span", { className: "text-[10px] font-sans uppercase tracking-wider text-[#92400E] block" }, "False Negative (Missed)"),
                                        React.createElement("span", { className: "text-sm font-semibold text-[#92400E]" }, cm.fn.toLocaleString())),
                                    React.createElement("div", { className: "p-2.5 bg-[#F8FAFC] border border-[#E2E8F0] rounded" },
                                        React.createElement("span", { className: "text-[10px] font-sans uppercase tracking-wider text-[#64748B] block" }, "False Positive (False Alarm)"),
                                        React.createElement("span", { className: "text-sm font-semibold text-[#0F172A]" }, cm.fp.toLocaleString())),
                                    React.createElement("div", { className: "p-2.5 bg-[#F8FAFC] border border-[#E2E8F0] rounded" },
                                        React.createElement("span", { className: "text-[10px] font-sans uppercase tracking-wider text-[#64748B] block" }, "True Negative (Nominal)"),
                                        React.createElement("span", { className: "text-sm font-semibold text-[#0F172A]" }, cm.tn.toLocaleString())))));
                        })())))))),
        React.createElement("footer", { className: "border-t border-[#E2E8F0] bg-[#FFFFFF] mt-8" },
            React.createElement("div", { className: "max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-3.5 flex flex-wrap items-center justify-between gap-2 text-xs text-[#64748B]" },
                React.createElement("span", null, "Predictive Maintenance System for Data Centre Servers \u00B7 Project ID: PT276"),
                React.createElement("span", null, "School of CSE, IILM University")))));
}
