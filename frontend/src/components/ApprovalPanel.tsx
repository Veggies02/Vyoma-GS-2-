import { useState } from "react";
import type { MissionState, PlanTrace, ValidatedOption } from "../types";
import { FormattedText } from "./FormattedText";

interface Props {
  state: MissionState;
  onApprove: (operator: string, optionId: string) => void;
  onReject: (operator: string, reason: string) => void;
}

/**
 * The approval gate.
 *
 * Four things are deliberate. The operator's name is required, because an approval
 * nobody can be attributed to is not an approval. An option must be selected
 * explicitly - there is no default and no highlighted "recommended" button, since a
 * pre-selected choice under time pressure is not a decision. The exact commands are
 * shown before approval, not a summary, because the operator is authorising those
 * commands and nothing else. And the options the twin rejected are shown too, with
 * the limit each one breached: an operator who cannot see what was ruled out cannot
 * tell a careful plan from a lucky one.
 */
export function ApprovalPanel({ state, onApprove, onReject }: Props) {
  const [operator, setOperator] = useState("");
  const [selected, setSelected] = useState<string | null>(null);
  const [reason, setReason] = useState("");
  const [showReject, setShowReject] = useState(false);

  const safe = state.validated_options.filter((item) => item.verdict === "TWIN_OK");
  const rejected = state.validated_options.filter((item) => item.verdict !== "TWIN_OK");
  const traces = new Map(state.plan_traces.map((trace) => [trace.option_id, trace]));

  if (!state.awaiting_approval && safe.length === 0 && rejected.length === 0) {
    return null;
  }

  const canApprove = operator.trim().length > 0 && selected !== null && state.awaiting_approval;

  return (
    <section className="panel panel-approval">
      <header className="panel-head">
        <h2>RECOVERY OPTIONS</h2>
        {state.awaiting_approval ? (
          <span className="pill pill-awaiting">YOUR DECISION</span>
        ) : (
          <span className="pill">{state.incident_status}</span>
        )}
      </header>

      {safe.length === 0 && rejected.length > 0 && (
        <p className="refusal">
          Every option was rejected by the digital twin, so there is nothing to
          approve. No safe recovery exists from this state with the available command
          set.
        </p>
      )}

      <div className="options">
        {safe.map((item) => (
          <OptionCard
            key={item.option.option_id}
            item={item}
            trace={traces.get(item.option.option_id)}
            selectable={state.awaiting_approval}
            selected={selected === item.option.option_id}
            onSelect={() => setSelected(item.option.option_id)}
          />
        ))}
      </div>

      {rejected.length > 0 && (
        <details className="rejected">
          <summary>
            {rejected.length} option{rejected.length > 1 ? "s" : ""} rejected by the
            digital twin
          </summary>
          {rejected.map((item) => (
            <div key={item.option.option_id} className="rejected-option">
              <div className="rejected-head">
                <strong>{item.option.option_id}</strong> {item.option.name}
              </div>
              <div className="mono muted">
                {item.option.steps.map((step) => step.action).join(" → ")}
              </div>
              <div className="twin-summary">{item.twin_summary}</div>
              {item.violations.map((violation, index) => (
                <div key={index} className="violation">
                  {violation.constraint} reached {violation.observed} against a limit of{" "}
                  {violation.limit}, at step {violation.step_index + 1}
                </div>
              ))}
            </div>
          ))}
        </details>
      )}

      {state.awaiting_approval && (
        <div className="approval-controls">
          <label className="field">
            <span>Operator</span>
            <input
              value={operator}
              onChange={(event) => setOperator(event.target.value)}
              placeholder="your name or callsign"
              autoComplete="off"
            />
          </label>

          <div className="approval-buttons">
            <button
              type="button"
              className="button button-primary"
              disabled={!canApprove}
              onClick={() => onApprove(operator.trim(), selected!)}
            >
              {selected
                ? `Approve ${selected} and uplink`
                : "Select an option to approve"}
            </button>
            <button
              type="button"
              className="button"
              onClick={() => setShowReject((previous) => !previous)}
            >
              Decline all
            </button>
          </div>

          {!operator.trim() && (
            <p className="hint">
              An approval has to be attributable, so your name is required before
              anything can be uplinked.
            </p>
          )}

          {showReject && (
            <div className="reject-box">
              <label className="field">
                <span>Reason for declining</span>
                <input
                  value={reason}
                  onChange={(event) => setReason(event.target.value)}
                  placeholder="e.g. holding for the next ground pass"
                />
              </label>
              <button
                type="button"
                className="button button-danger"
                disabled={!operator.trim()}
                onClick={() => {
                  onReject(operator.trim(), reason.trim() || "no reason given");
                  setShowReject(false);
                  setReason("");
                }}
              >
                Confirm: send nothing
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

function OptionCard({
  item,
  trace,
  selectable,
  selected,
  onSelect,
}: {
  item: ValidatedOption;
  trace: PlanTrace | undefined;
  selectable: boolean;
  selected: boolean;
  onSelect: () => void;
}) {
  const { option } = item;
  return (
    <article
      className={`option option-risk-${option.risk_level.toLowerCase()}${
        selected ? " option-selected" : ""
      }`}
    >
      <label className="option-head">
        {selectable && (
          <input
            type="radio"
            name="recovery-option"
            checked={selected}
            onChange={onSelect}
          />
        )}
        <div>
          <div className="option-title">
            {option.option_id} · {option.name}
          </div>
          <div className="option-meta">
            <span className={`pill pill-${option.risk_level.toLowerCase()}`}>
              {option.risk_level} OPERATIONAL RISK
            </span>
            <span className="pill pill-twin-passed">TWIN PASSED</span>
            <span className="pill pill-muted">~{Math.round(option.estimated_time)}s {option.subsystems_affected.join(", ")}</span>
          </div>
        </div>
      </label>

      <ol className="steps">
        {option.steps.map((step) => (
          <li key={step.step_id}>
            <span className="mono step-action">{step.action}</span>
            <span className="muted"> {step.expected_response}</span>
          </li>
        ))}
      </ol>

      <div className="rationale">
        <FormattedText text={option.rationale} />
      </div>
      <div className="twin-summary">{item.twin_summary}</div>

      {trace && (
        <details className="trace">
          <summary>
            Planner reasoning · objective {trace.objective_achieved.toFixed(1)} of{" "}
            {trace.objective_target.toFixed(1)}
            {trace.objective_met ? "" : " (containment only)"}
          </summary>
          <ol>
            {trace.trace.map((entry, index) => (
              <li key={index} className={entry.accepted ? "accepted" : "rejected-step"}>
                <span className="mono">{entry.tried}</span> — {entry.observation}
              </li>
            ))}
          </ol>
          {trace.dropped.length > 0 && (
            <ul className="dropped">
              {trace.dropped.map((item, index) => (
                <li key={index}>
                  <span className="mono">{item.action}</span> dropped: {item.reason}
                </li>
              ))}
            </ul>
          )}
        </details>
      )}
    </article>
  );
}
