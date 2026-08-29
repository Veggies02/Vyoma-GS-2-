import type { AgentName, AgentStatus } from "../types";

const ROLE: Record<AgentName, string> = {
  ARGUS: "detect",
  CASSANDRA: "diagnose",
  HERMES: "plan",
  PROMETHEUS: "validate",
  ARES: "execute",
  CHRONICLE: "document",
};

interface Props {
  agents: { agent: AgentName; status: AgentStatus }[];
  stageLog: string[];
  awaitingApproval: boolean;
}

export function AgentStrip({ agents, stageLog, awaitingApproval }: Props) {
  const detail = new Map(
    stageLog.map((line) => {
      const [agent, ...rest] = line.split(": ");
      return [agent, rest.join(": ")];
    }),
  );

  return (
    <section className="panel">
      <header className="panel-head">
        <h2>PIPELINE</h2>
        {awaitingApproval && <span className="pill pill-awaiting">AWAITING APPROVAL</span>}
      </header>

      <ol className="agent-strip">
        {agents.map(({ agent, status }, index) => {
          const isActiveGate = status === "RUNNING";
          return (
            <li key={agent} className={`agent agent-${status.toLowerCase()} ${isActiveGate ? 'agent-active-gate' : ''}`}>
              <div className="agent-index">{index + 1} {agent} <span className="agent-role">{ROLE[agent]}</span></div>
            <div className="agent-body">
              <div className="agent-status">{status}</div>
              {detail.get(agent) && (
                <div className="agent-detail">{detail.get(agent)}</div>
              )}
            </div>

          </li>
          );
        })}
      </ol>
    </section>
  );
}
