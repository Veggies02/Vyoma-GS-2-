import type { MissionState } from "../types";
import { FormattedText } from "./FormattedText";

interface Props {
  state: MissionState;
}

export function DiagnosisPanel({ state }: Props) {
  const { detection, diagnosis } = state;

  if (!detection.anomaly_type) {
    return (
      <section className="panel">
        <header className="panel-head">
          <h2>Diagnosis</h2>
        </header>
        <p className="muted">
          System is healthy. No anomalies detected. Waiting for monitor to raise one.
        </p>
      </section>
    );
  }

  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Diagnosis</h2>
        <div className="panel-head-meta">
          <span className={`pill pill-${(detection.severity ?? "low").toLowerCase()}`}>
            {detection.severity}
          </span>
          <span className="pill pill-anomaly">{detection.anomaly_type}</span>
          {detection.is_early_warning && <span className="pill pill-warning">early warning</span>}
        </div>
      </header>

      <div className="detection-line">
        <span className="muted">detector confidence</span>
        <strong className="mono">
          {detection.confidence !== null ? `${(detection.confidence * 100).toFixed(0)}%` : "--"}
        </strong>
        <span className="muted">on</span>
        <span className="mono">
          {Object.entries(detection.channel_errors)
            .sort((a, b) => b[1] - a[1])
            .slice(0, 3)
            .map(([channel, value]) => `${channel} ${value.toFixed(2)}`)
            .join(", ")}
        </span>
      </div>

      {diagnosis.root_cause_summary ? (
        <div className="root-cause">
          <FormattedText text={diagnosis.root_cause_summary} />
        </div>
      ) : (
        <p className="refusal">
          No causal path in the graph explained this detection, so no root cause was
          named. Nothing downstream was planned - the system refuses rather than
          guessing.
        </p>
      )}

      {diagnosis.causal_chain.length > 0 && (
        <div className="chain">
          {diagnosis.causal_chain.map((link, index) => (
            <span key={`${link.source}-${index}`} className="chain-part">
              <span className="chain-node">{pretty(link.source)}</span>
              <span className="chain-relation">{link.relation.toLowerCase()}</span>
              {index === diagnosis.causal_chain.length - 1 && (
                <span className="chain-node chain-terminal">{pretty(link.target)}</span>
              )}
            </span>
          ))}
        </div>
      )}

      {diagnosis.event_log_evidence.length > 0 && (
        <div className="evidence">
          <h3>Corroborating event log</h3>
          <ul>
            {diagnosis.event_log_evidence.map((item, index) => (
              <li key={index}>
                <span className="mono muted">{item.timestamp}</span>{" "}
                <span className="chip chip-small">{item.kind}</span> {item.detail}{" "}
                <span className="muted">(matched “{item.matched_keyword}”)</span>
              </li>
            ))}
          </ul>
        </div>
      )}

      {diagnosis.similar_incidents.length > 0 && (
        <div className="evidence">
          <h3>Precedents</h3>
          <ul>
            {diagnosis.similar_incidents.map((item) => (
              <li key={item.incident_id}>
                <strong>{item.incident_id}</strong>{" "}
                <span className="muted">
                  ({(item.similarity * 100).toFixed(0)}% similar)
                </span>{" "}
                {item.resolution}
              </li>
            ))}
          </ul>
        </div>
      )}
    </section>
  );
}

// Ontology ids are readable but shouty. Stripped of their prefix and underscores
// they read as English without losing which node is meant.
function pretty(id: string): string {
  return id.replace(/^(RC_|M_|S_)/, "").replace(/_/g, " ").toLowerCase();
}
