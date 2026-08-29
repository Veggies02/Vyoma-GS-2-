import type { EventLogEntry } from "../types";

interface Props {
  events: EventLogEntry[];
}

export function EventLog({ events }: Props) {
  return (
    <section className="panel">
      <header className="panel-head">
        <h2>EVENT LOG</h2>
        <span className="pill pill-muted-bg">{events.length} recent</span>
      </header>

      {events.length === 0 ? (
        <p className="muted">Nothing logged yet.</p>
      ) : (
        <ul className="event-log">
          {events.map((entry, index) => (
            <li key={index} className={`event event-${entry.kind.toLowerCase()}`}>
              <span className="mono muted">{entry.timestamp.slice(11, 19)}</span>
              <span className="chip chip-small">{entry.kind}</span>
              <span>{entry.detail}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
