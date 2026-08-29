import type { MissionState } from "../types";

interface Props {
  state: MissionState;
}

export function ExecutionPanel({ state }: Props) {
  if (state.execution_log.length === 0 && !state.execution_summary) return null;

  const breaches = Object.entries(state.limit_checks).filter(
    ([, check]) => !check.within,
  );
  const closed = state.incident_status === "CLOSED";

  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Execution</h2>
        <span className={closed ? "chip chip-ok" : "chip chip-warning"}>
          {closed ? "incident closed" : "incident open"}
        </span>
      </header>

      {state.commands_sent.length > 0 && (
        <div className="commands">
          <span className="muted">uplinked</span>
          {state.commands_sent.map((command, index) => (
            <span key={index} className="mono chip chip-small">
              {command}
            </span>
          ))}
        </div>
      )}

      {state.execution_log.length > 0 && (
        <ol className="execution-log">
          {state.execution_log.map((record, index) => (
            <li key={index} className={`record record-${record.status.toLowerCase()}`}>
              <span className="record-step mono">{record.step}</span>
              <span className="record-status">{record.status}</span>
              <span className="record-log">{record.log}</span>
            </li>
          ))}
        </ol>
      )}

      {Object.keys(state.limit_checks).length > 0 && (
        <table className="checks">
          <thead>
            <tr>
              <th>Parameter</th>
              <th>Observed</th>
              <th>Limit</th>
              <th>Within</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(state.limit_checks).map(([name, check]) => (
              <tr key={name} className={check.within ? "" : "row-breach"}>
                <td>{name.replace(/_/g, " ")}</td>
                <td className="mono">{check.observed}</td>
                <td className="mono">{check.limit}</td>
                <td>{check.within ? "yes" : "NO"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      {/* The case worth being loud about: every command was acknowledged and the
          spacecraft is still out of limits. An ack is not a recovery. */}
      {breaches.length > 0 && (
        <p className="refusal">
          Commands were acknowledged, but{" "}
          {breaches.map(([name]) => name.replace(/_/g, " ")).join(" and ")} remains
          outside limits. The incident stays open.
        </p>
      )}

      {state.execution_summary && <p className="summary">{state.execution_summary}</p>}
    </section>
  );
}
