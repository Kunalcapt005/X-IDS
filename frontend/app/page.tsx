"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  createSession,
  getAlerts,
  getHealth,
  getModels,
  getSession,
  getSessionOverview,
  uploadDataset,
} from "../lib/api";

import type {
  Alert,
  Health,
  ModelInfo,
  SessionOverview,
  SessionSummary,
} from "../types/api";



const metric = (v?: number) =>
  typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "—";

const attack = (label: string) =>
  label.trim().toLowerCase() !== "normal";

const time = (v: string) => {
  const d = new Date(v);

  return Number.isNaN(d.getTime())
    ? "—"
    : d.toLocaleTimeString([], {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
};

export default function DashboardPage() {
  const [health, setHealth] = useState<Health | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [model, setModel] = useState("");
  const [session, setSession] = useState<SessionSummary | null>(null);
  const [alerts, setAlerts] = useState<Alert[]>([]);
  const [overview, setOverview] = useState<SessionOverview | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [stream, setStream] = useState("Disconnected");

  const [datasetFile, setDatasetFile] = useState<File | null>(null);
  const [datasetName, setDatasetName] = useState(
    "UNSW_NB15_testing-set.csv"
  );

  const socket = useRef<WebSocket | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [h, m] = await Promise.all([
        getHealth(),
        getModels(),
      ]);

      setHealth(h);
      setModels(m.models || []);

      setModel(
        (v) =>
          v ||
          h.default_model ||
          m.default_model ||
          m.models?.[0]?.model_file ||
          ""
      );
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "API unavailable"
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const load = useCallback(async (id: number) => {
    try {
      const [s, a, o] = await Promise.all([
        getSession(id),
        getAlerts(id),
        getSessionOverview(id),
      ]);

      setSession(s);
      setAlerts(a.alerts || []);
      setOverview(o);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not load session"
      );
    }
  }, []);

  useEffect(() => {
    if (
      !session?.id ||
      ["completed", "failed", "cancelled"].includes(session.status)
    ) {
      return;
    }

    const t = window.setInterval(() => {
      void load(session.id);
    }, 2500);

    return () => clearInterval(t);
  }, [session?.id, session?.status, load]);

  useEffect(() => {
    if (!session?.id) return;

    const base = (
      process.env.NEXT_PUBLIC_API_BASE_URL ??
      "http://localhost:8000"
    ).replace(/^http/, "ws");

    const ws = new WebSocket(
      `${base}/sessions/${session.id}/stream`
    );

    socket.current = ws;

    ws.onopen = () => setStream("Connected");

    ws.onclose = () => setStream("Disconnected");

    ws.onerror = () => setStream("Error");

    ws.onmessage = (e) => {
      try {
        const m = JSON.parse(e.data);

        if (m.type === "alert") {
          setAlerts((a) =>
            [
              {
                id: m.alert_id,
                flow_id: m.flow_id,
                predicted_label: m.predicted_label,
                confidence: m.confidence,
                severity: m.severity,
                created_at:
                  m.created_at ?? new Date().toISOString(),
              },
              ...a,
            ].slice(0, 100)
          );

          void load(session.id);
        } else if (m.type?.startsWith("session_")) {
          void load(session.id);
        }
      } catch {
        // Ignore invalid WebSocket messages.
      }
    };

    return () => {
      ws.close();
      socket.current = null;
    };
  }, [session?.id, load]);

  const start = async () => {
    if (!model || starting) return;

    setStarting(true);
    setError("");

    try {
      let datasetSource = "UNSW_NB15_testing-set.csv";

      if (datasetFile) {
        const uploaded = await uploadDataset(datasetFile);

        datasetSource = uploaded.dataset_source;
        setDatasetName(uploaded.filename);
      } else {
        setDatasetName("UNSW_NB15_testing-set.csv");
      }

      const s = await createSession({
        model_file: model,
        dataset_source: datasetSource,
        replay_rate: 50,
        max_flows: 250,
      });

      setAlerts([]);
      setOverview(null);

      setSession({
        ...s,
        flow_count: 0,
        alert_count: 0,
      });

      await load(s.id);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not start replay"
      );
    } finally {
      setStarting(false);
    }
  };

  const attackCount = overview?.attack_count ?? 0;
  const critical = overview?.high_critical_count ?? 0;
  const normal = overview?.normal_count ?? 0;

  const distribution = overview?.distribution ?? [];
  const timeline = overview?.timeline ?? [];

  const active = models.find((m) => m.model_file === model);
  const status = session?.status ?? "idle";

  return (
    <main className="shell">

      <section className="main">
        <header className="topbar">
          <span>
            Security / <b>Overview</b>
          </span>

          <div className="topright">
            <span
              className={
                health?.status === "ok" ? "online" : "offline"
              }
            >
              ●{" "}
              {health?.status === "ok"
                ? "API connected"
                : "API disconnected"}
            </span>

            <b className="avatar">XA</b>
          </div>
        </header>

        <div className="content">
          <div className="heading">
            <div>
              <small className="eyebrow">
                SECURITY OPERATIONS CENTER{" "}
                <i>● REPLAY-BASED</i>
              </small>

              <h1>Threat overview</h1>

              <p>
                Network detection, threat intelligence and model
                telemetry.
              </p>
            </div>

            <div className="controls">
              <label>
                ACTIVE MODEL

                <select
                  value={model}
                  onChange={(e) => setModel(e.target.value)}
                >
                  <option value="">Select model</option>

                  {models.map((m) => (
                    <option
                      key={m.model_file}
                      value={m.model_file}
                    >
                      {m.name}
                    </option>
                  ))}
                </select>
              </label>

              <button
                onClick={start}
                disabled={
                  starting ||
                  !model ||
                  !health?.database_available
                }
              >
                {starting
                  ? datasetFile
                    ? "Uploading & starting…"
                    : "Starting…"
                  : "▷ Start replay"}
              </button>
            </div>
          </div>

          <div className="datasetPicker">
            <label>
              REPLAY DATASET

              <input
                type="file"
                accept=".csv,text/csv"
                onChange={(e) =>
                  setDatasetFile(
                    e.target.files?.[0] ?? null
                  )
                }
              />
            </label>

            <span className="datasetHint">
              Choose a CSV to upload, or leave empty to use the
              bundled UNSW-NB15 testing dataset. Required columns:
              model features and attack_cat.
            </span>

            <span className="datasetSelected">
              {datasetFile
                ? `Selected: ${datasetFile.name}`
                : `Current default: ${datasetName}`}
            </span>
          </div>

          {error && (
            <div className="error">
              {error}

              <button onClick={() => setError("")}>
                ×
              </button>
            </div>
          )}

          {health?.status === "ok" &&
            !health.database_available && (
              <div className="notice">
                API is reachable, but the database is unavailable.
                Replay sessions require the configured database.
              </div>
            )}

          <div className="metrics">
            <Metric
              icon="⌁"
              label="TOTAL FLOWS PROCESSED"
              value={session?.flow_count ?? 0}
              note={
                session
                  ? `Session #${session.id}`
                  : "No replay session"
              }
            />

            <Metric
              icon="⌑"
              tone="red"
              label="ATTACK DETECTIONS"
              value={attackCount}
              note="Session-wide predictions excluding Normal"
            />

            <Metric
              icon="⚠"
              tone="amber"
              label="HIGH / CRITICAL"
              value={critical}
              note="Session-wide high / critical alerts"
            />

            <Metric
              icon="◉"
              label="NORMAL TRAFFIC"
              value={normal}
              note="Session-wide Normal predictions"
            />
          </div>

          <div className="grid">
            <section className="panel globePanel">
              <PanelTitle
                title="Network activity"
                subtitle="Conceptual network visualization · no geolocation data in source dataset"
                tag="VISUAL OVERVIEW"
              />

              <div className="globeArea">
                <div className="glow" />

                <svg
                  viewBox="0 0 600 360"
                  role="img"
                  aria-label="Decorative dotted network globe"
                >
                  <defs>
                    <pattern
                      id="dots"
                      width="8"
                      height="8"
                      patternUnits="userSpaceOnUse"
                    >
                      <circle
                        cx="2"
                        cy="2"
                        r="1.5"
                        fill="#28dba5"
                      />
                    </pattern>

                    <clipPath id="sphere">
                      <circle cx="300" cy="180" r="148" />
                    </clipPath>
                  </defs>

                  <circle
                    cx="300"
                    cy="180"
                    r="148"
                    fill="#0d211b"
                    stroke="#1c7658"
                  />

                  <g clipPath="url(#sphere)">
                    <rect
                      x="145"
                      y="25"
                      width="310"
                      height="310"
                      fill="url(#dots)"
                    />

                    <path
                      d="M160 105 195 78 224 88 237 111 220 128 229 150 205 160 190 143 168 151 150 132ZM250 165 277 153 296 168 290 191 269 200 256 185ZM302 90 333 75 362 90 377 112 359 130 341 119 326 141 307 126ZM350 169 379 154 412 170 421 197 399 213 380 198 360 210ZM250 220 274 210 293 224 287 253 265 270 247 250Z"
                      fill="#27c995"
                      opacity=".2"
                    />
                  </g>

                  <ellipse
                    cx="300"
                    cy="180"
                    rx="148"
                    ry="52"
                    fill="none"
                    stroke="#1a805e"
                    opacity=".5"
                  />

                  <path
                    d="M170 180Q300 82 430 180"
                    fill="none"
                    stroke="#35e0ac"
                    opacity=".7"
                  />

                  <circle
                    cx="300"
                    cy="32"
                    r="3"
                    fill="#6fffd0"
                  />
                </svg>

                <div className="globeLabel">
                  ● NETWORK VISUALIZATION
                  <span>{datasetName.toUpperCase()}</span>
                </div>
              </div>

              <div className="globeStats">
                <div>
                  <small>SESSION STATUS</small>
                  <b className={status === "running" ? "green" : ""}>
                    {status.toUpperCase()}
                  </b>
                </div>

                <div>
                  <small>REPLAY RATE</small>
                  <b>
                    {session
                      ? `${session.replay_rate} flows/s`
                      : "—"}
                  </b>
                </div>

                <div>
                  <small>STREAM</small>
                  <b>{stream.toUpperCase()}</b>
                </div>
              </div>
            </section>

            <section className="panel">
              <PanelTitle
                title="Detection activity"
                subtitle="All replay detections, grouped by second"
                tag="RECENT EVENTS"
              />

              <div className="chart">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart data={timeline}>
                    <defs>
                      <linearGradient
                        id="fill"
                        x1="0"
                        y1="0"
                        x2="0"
                        y2="1"
                      >
                        <stop
                          offset="0%"
                          stopColor="#28d7a0"
                          stopOpacity={0.3}
                        />

                        <stop
                          offset="100%"
                          stopColor="#28d7a0"
                          stopOpacity={0}
                        />
                      </linearGradient>
                    </defs>

                    <CartesianGrid
                      stroke="#202e27"
                      strokeDasharray="3 5"
                      vertical={false}
                    />

                    <XAxis
                      dataKey="time"
                      tick={{
                        fill: "#829087",
                        fontSize: 10,
                      }}
                      axisLine={false}
                      tickLine={false}
                    />

                    <YAxis
                      allowDecimals={false}
                      tick={{
                        fill: "#829087",
                        fontSize: 10,
                      }}
                      axisLine={false}
                      tickLine={false}
                    />

                    <Tooltip
                      contentStyle={{
                        background: "#101713",
                        border: "1px solid #254537",
                        borderRadius: 8,
                      }}
                    />

                    <Area
                      dataKey="count"
                      type="monotone"
                      stroke="#28d7a0"
                      fill="url(#fill)"
                      strokeWidth={2}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>

              <div className="chartFoot">
                <span>● Alert records per second</span>
                <span>
                  {overview?.alert_count ?? 0} total records
                </span>
              </div>
            </section>

            <section className="panel">
              <PanelTitle
                title="Threat distribution"
                subtitle="Predicted attack categories in current session"
              />

              {distribution.length ? (
                <div className="bars">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={distribution}
                      layout="vertical"
                      margin={{
                        left: 8,
                        right: 14,
                      }}
                    >
                      <CartesianGrid
                        stroke="#202e27"
                        strokeDasharray="3 5"
                        horizontal={false}
                      />

                      <XAxis
                        type="number"
                        tick={{
                          fill: "#829087",
                          fontSize: 10,
                        }}
                        axisLine={false}
                        tickLine={false}
                      />

                      <YAxis
                        type="category"
                        dataKey="name"
                        width={112}
                        tick={{
                          fill: "#aab5ae",
                          fontSize: 10,
                        }}
                        axisLine={false}
                        tickLine={false}
                      />

                      <Tooltip
                        contentStyle={{
                          background: "#101713",
                          border: "1px solid #254537",
                        }}
                      />

                      <Bar
                        dataKey="count"
                        fill="#28c994"
                        radius={[0, 5, 5, 0]}
                        barSize={13}
                      />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <Empty text="No attack predictions recorded yet." />
              )}
            </section>

            <section className="panel">
              <PanelTitle
                title="Model intelligence"
                subtitle="Selected artifact and recorded evaluation"
              />

              {active ? (
                <>
                  <div className="modelName">
                    <b>⬡</b>

                    <div>
                      <strong>{active.name}</strong>
                      <small>{active.model_file}</small>
                    </div>

                    <i>SELECTED</i>
                  </div>

                  <div className="modelStats">
                    <div>
                      <small>FEATURES</small>
                      <b>{active.feature_count ?? "—"}</b>
                    </div>

                    <div>
                      <small>VALIDATION MACRO-F1</small>
                      <b>
                        {metric(
                          active.evaluation_metrics?.validation
                            ?.macro_f1
                        )}
                      </b>
                    </div>

                    <div>
                      <small>TEST MACRO-F1</small>
                      <b>
                        {metric(
                          active.evaluation_metrics?.test?.macro_f1
                        )}
                      </b>
                    </div>
                  </div>

                  <p className="footnote">
                    Stored evaluation results, not live session
                    accuracy.
                  </p>
                </>
              ) : (
                <Empty
                  text={
                    loading
                      ? "Loading model registry…"
                      : "No model artifact available."
                  }
                />
              )}
            </section>

            <section className="panel alerts">
              <PanelTitle
                title="Latest detections"
                subtitle="Most recent predictions from the selected replay"
                tag={`${alerts.length} LATEST`}
              />

              {alerts.length ? (
                <div className="tableWrap">
                  <table>
                    <thead>
                      <tr>
                        <th>CLASSIFICATION</th>
                        <th>CONFIDENCE</th>
                        <th>SEVERITY</th>
                        <th>TIME</th>
                      </tr>
                    </thead>

                    <tbody>
                      {alerts.slice(0, 8).map((a) => (
                        <tr
                          key={`${a.id}-${a.created_at}`}
                        >
                          <td>
                            <i
                              className={`attackDot ${
                                attack(a.predicted_label)
                                  ? "danger"
                                  : "safe"
                              }`}
                            />

                            {a.predicted_label}
                          </td>

                          <td>
                            {(a.confidence * 100).toFixed(1)}%
                          </td>

                          <td>
                            <span
                              className={`severity ${a.severity.toLowerCase()}`}
                            >
                              {a.severity}
                            </span>
                          </td>

                          <td>{time(a.created_at)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              ) : (
                <Empty text="No detection records yet. Start a replay to populate this feed." />
              )}
            </section>
          </div>

          <footer>
            X-IDS <i>·</i> Network intrusion detection <i>·</i>{" "}
            Replay data is simulated from UNSW-NB15, not live packet
            capture.
          </footer>
        </div>
      </section>
    </main>
  );
}

function Metric({
  icon,
  label,
  value,
  note,
  tone = "",
}: {
  icon: string;
  label: string;
  value: number;
  note: string;
  tone?: string;
}) {
  return (
    <article className="metric">
      <b className={tone}>{icon}</b>

      <div>
        <small>{label}</small>
        <strong>{value.toLocaleString()}</strong>
        <span>{note}</span>
      </div>
    </article>
  );
}

function PanelTitle({
  title,
  subtitle,
  tag,
}: {
  title: string;
  subtitle: string;
  tag?: string;
}) {
  return (
    <div className="panelTitle">
      <div>
        <h2>{title}</h2>
        <p>{subtitle}</p>
      </div>

      {tag && <span>{tag}</span>}
    </div>
  );
}

function Empty({ text }: { text: string }) {
  return (
    <div className="empty">
      <b>◌</b>
      {text}
    </div>
  );
}