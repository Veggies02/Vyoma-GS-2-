import { AgentStrip } from "./components/AgentStrip";
import { ApprovalPanel } from "./components/ApprovalPanel";
import { DiagnosisPanel } from "./components/DiagnosisPanel";
import { EventLog } from "./components/EventLog";
import { ExecutionPanel } from "./components/ExecutionPanel";
import { RunbookPanel } from "./components/RunbookPanel";
import { TelemetryPanel } from "./components/TelemetryPanel";
import { useMission } from "./useMission";

export function App() {
  const mission = useMission();
  const { state, health } = mission;

  return (
    <div className="app">
      <header className="masthead">
        <div className="brand">
          <h1>VYOMA</h1>
        </div>


      </header>

      {/* Neo4j down is called out rather than left to be discovered when a fault is
          injected and nothing gets diagnosed. */}
      {health && !health.diagnosis_available && (
        <div className="banner banner-warning">
          Neo4j is not connected, so detections cannot be diagnosed and no recovery
          can be planned. Start it with <code>docker compose up -d neo4j</code> then{" "}
          <code>python scripts/seed_cassandra.py</code>.
        </div>
      )}

      {mission.error && (
        <div className="banner banner-error">
          <span>{mission.error}</span>
          <button type="button" className="button button-small" onClick={mission.dismissError}>
            dismiss
          </button>
        </div>
      )}


      <div style={{ display: "flex", gap: "24px", marginBottom: "24px", flexWrap: "wrap" }}>
        <div style={{ flex: "1.6", minWidth: "340px", borderRadius: "12px", overflow: "hidden", border: "1px solid var(--line)" }}>
          <iframe
            title="International Space Station (ISS)"
            width="100%"
            height="100%"
            style={{ minHeight: "400px" }}
            src="https://sketchfab.com/models/b7d40d89fcbd4c998462380545f391b6/embed?autostart=0&preload=0&ui_hint=2"
            loading="lazy"
            frameBorder="0"
            allow="autoplay; fullscreen; xr-spatial-tracking"
            allowFullScreen
            {...{ mozallowfullscreen: "true", webkitallowfullscreen: "true" }}
          ></iframe>
        </div>

        <div style={{ flex: "1", minWidth: "340px" }}>
          <TelemetryPanel
            telemetry={mission.telemetry}
            series={mission.series}
            warning={mission.warning}
            eclipse={Boolean(state?.eclipse)}
          />
        </div>
      </div>

      <div className="layout">
        <div className="column column-wide">
          {state && (
            <AgentStrip
              agents={state.agents}
              stageLog={state.stage_log}
              awaitingApproval={state.awaiting_approval}
            />
          )}
          {state && (
            <ApprovalPanel
              state={state}
              onApprove={mission.approve}
              onReject={mission.reject}
            />
          )}
        </div>

        <div className="column">
          {state && <DiagnosisPanel state={state} />}
          {state && <ExecutionPanel state={state} />}
        </div>
      </div>

      <div style={{ marginTop: "40px", paddingTop: "40px", borderTop: "2px dashed var(--line)" }}>
        <h2 style={{ marginBottom: "24px" }}>System Logs & Archive</h2>
        <div className="layout">
          <div className="column column-wide">
            <RunbookPanel
              runbooks={mission.runbooks}
              activeId={state?.runbook_id ?? null}
            />
          </div>

          <div className="column">
            <EventLog events={mission.events} />
          </div>
        </div>
      </div>

      <footer className="footer muted">
        <div className="footer-brand">VYOMA</div>
        <div className="footer-copyright">
          © 2026 VYOMA SPACE OPERATIONS • AUTONOMOUS ANOMALY RESPONSE SYSTEM
        </div>
        <div className="footer-links">
          <a href="#">Privacy Policy</a>
          <a href="#">Operator Manual</a>
          <a href="#">Protocol v4.2</a>
        </div>
      </footer>
    </div>
  );
}
