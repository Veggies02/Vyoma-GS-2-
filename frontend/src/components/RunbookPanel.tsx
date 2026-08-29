import { api } from "../api";
import type { RunbookRow } from "../types";

interface Props {
  runbooks: RunbookRow[];
  activeId: string | null;
}

export function RunbookPanel({ runbooks, activeId }: Props) {
  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Runbook archive</h2>
        <span className="muted">{runbooks.length} stored</span>
      </header>

      {runbooks.length === 0 ? (
        <p className="muted">
          No runbooks yet. One is written for every incident, including those where
          nothing was executed.
        </p>
      ) : (
        <ul className="runbooks">
          {runbooks.map((row) => (
            <li
              key={row.runbook_id}
              className={row.runbook_id === activeId ? "runbook active" : "runbook"}
            >
              <div className="runbook-head">
                <span className="mono">{row.runbook_id}</span>
                <span className={row.closed ? "chip chip-ok" : "chip chip-warning"}>
                  {row.closed ? "closed" : "open"}
                </span>
              </div>
              <div className="runbook-meta muted">
                {row.anomaly_type ?? "unclassified"}
                {row.root_cause ? ` · ${row.root_cause}` : ""} · {row.generated_at}
              </div>
              <div className="runbook-links">
                <a href={api.runbookMarkdownUrl(row.runbook_id)} target="_blank" rel="noreferrer">
                  markdown
                </a>
                <a href={api.runbookPdfUrl(row.runbook_id)} target="_blank" rel="noreferrer">
                  PDF
                </a>
              </div>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
