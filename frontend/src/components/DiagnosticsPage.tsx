import { useState } from 'react';
import { FormattedText } from './FormattedText';
import type { ValidatedOption, RunbookRow } from '../types';

interface MissionContext {
  state: any;
  runbooks: RunbookRow[];
  approve: (operator: string, optionId: string) => void;
  reject: (operator: string, reason: string) => void;
}

interface Props {
  mission: MissionContext;
}

export function DiagnosticsPage({ mission }: Props) {
  const { state, runbooks, approve, reject } = mission;
  const [operator, setOperator] = useState("");
  const [selected, setSelected] = useState<string | null>(null);

  const anomalyType = state?.detection?.anomaly_type || "No active anomaly";
  const severity = state?.detection?.severity || "LOW";
  const incidentId = state?.runbook_id || "Awaiting ID";

  const safeOptions = state?.validated_options?.filter((item: ValidatedOption) => item.verdict === "TWIN_OK") || [];

  return (
    <div className="diagnostics-layout">
      {/* Sidebar */}
      <div className="diag-sidebar panel">
        <div className="diag-sidebar-header">
          <h2>
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/><path d="M12 7v5l4 2"/></svg>
            Recent Anomaly Events
          </h2>
          <p>Chronological log of system irregularities.</p>
        </div>

        {runbooks.map((rb) => (
          <div key={rb.runbook_id} className={`diag-event-card ${rb.runbook_id === state?.runbook_id ? 'active' : ''}`}>
            <div className="diag-event-meta">
              <span className="diag-time">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg> 
                {rb.generated_at}
              </span>
              <span className={`diag-pill ${rb.severity === 'HIGH' || rb.severity === 'CRITICAL' ? 'critical' : rb.severity === 'MEDIUM' ? 'investigating' : 'resolved'}`}>
                {rb.severity || 'LOW'}
              </span>
            </div>
            <h3>{rb.anomaly_type?.replace(/_/g, " ") || 'Unknown Anomaly'}</h3>
            <p>{rb.root_cause}</p>
          </div>
        ))}
        {runbooks.length === 0 && (
          <div style={{ padding: '20px', color: 'var(--muted)', fontSize: '13px' }}>
            No past incidents found.
          </div>
        )}
      </div>

      {/* Main Content */}
      <div className="diag-main panel">
        <div className="diag-main-header">
          <div className="diag-main-meta">
            <span className={`diag-pill-large ${severity === 'HIGH' || severity === 'CRITICAL' ? 'critical-outline' : ''}`}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
              {severity}
            </span>
            <span className="diag-id">ID: {incidentId}</span>
          </div>
        </div>
        
        <h1 className="diag-title">{anomalyType.replace(/_/g, " ")}</h1>

        {!state?.diagnosis?.root_cause_summary ? (
          <div className="banner banner-warning" style={{ marginTop: '20px' }}>
            Waiting for diagnosis... (System is monitoring for anomalies)
          </div>
        ) : (
          <div className="diag-columns">
            {/* Left Column */}
            <div className="diag-col-left">
              <div className="diag-card bg-blueish">
                <h2 className="diag-card-title">
                  <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><polyline points="10 9 9 9 8 9"/></svg>
                  Problem Summary
                </h2>
                <FormattedText text={state.diagnosis.root_cause_summary} />
              </div>

              {state.plan_traces && state.plan_traces.length > 0 && (
                <div className="diag-card border-grey">
                  <h2 className="diag-card-title">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/><polyline points="11 8 11 11 14 14"/></svg>
                    Planner Options Analysed
                  </h2>
                  <p>Planner evaluated the following constraints for recovery options.</p>
                  <ul className="diag-list">
                    {state.plan_traces.map((trace: any) => (
                      <li key={trace.option_id}>
                        <strong>{trace.option_id}:</strong> {trace.objective_achieved.toFixed(1)} of {trace.objective_target.toFixed(1)} target reached. {trace.objective_met ? 'Full resolution.' : 'Containment only.'}
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>

            {/* Right Column */}
            <div className="diag-col-right">
              <h2 className="diag-card-title">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M11 4H4a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2v-7"/><path d="M18.5 2.5a2.121 2.121 0 0 1 3 3L12 15l-4 1 1-4 9.5-9.5z"/></svg>
                Diagnostic Steps Performed
              </h2>
              
              <div className="diag-stepper">
                {(state.stage_log || []).map((logStr: string, idx: number) => {
                  const isLast = idx === state.stage_log.length - 1;
                  const isWaiting = state.awaiting_approval && isLast;
                  const parts = logStr.split(":");
                  const agentStr = parts[0];
                  const detail = parts.slice(1).join(":").trim();
                  
                  return (
                    <div key={idx} className={`diag-step ${isWaiting ? 'in-progress' : 'completed'}`}>
                      <div className="diag-step-icon">
                        {isWaiting ? <div className="inner-circle"></div> : (
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
                        )}
                      </div>
                      <div className="diag-step-content">
                        <div className={`diag-step-time ${isWaiting ? 'highlight' : ''}`}>{agentStr} {isWaiting ? '(In Progress)' : ''}</div>
                        <div className="diag-step-title">{agentStr} Step</div>
                        <div className="diag-step-desc">
                          <FormattedText text={detail || logStr} />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {state.awaiting_approval && safeOptions.length > 0 && (
                <div className="diag-action-card">
                  <div className="diag-action-header">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/><line x1="10" y1="9" x2="8" y2="9"/></svg>
                    Action Required
                  </div>
                  <p>Choose an option below to authorize uplink and resolve this anomaly.</p>
                  
                  {safeOptions.map((opt: ValidatedOption) => (
                    <div key={opt.option.option_id} style={{ marginBottom: '12px' }}>
                      <label style={{ display: 'flex', alignItems: 'flex-start', gap: '8px', cursor: 'pointer', fontSize: '13px' }}>
                        <input 
                          type="radio" 
                          name="diag-action" 
                          checked={selected === opt.option.option_id}
                          onChange={() => setSelected(opt.option.option_id)}
                          style={{ marginTop: '3px' }}
                        />
                        <div>
                          <strong>{opt.option.name}</strong>
                          <div style={{ color: 'var(--muted)', fontSize: '12px' }}>
                            {opt.option.steps.map(s => s.action).join(" -> ")}
                          </div>
                        </div>
                      </label>
                    </div>
                  ))}

                  <div style={{ marginTop: '16px', display: 'flex', gap: '12px', alignItems: 'center', flexWrap: 'wrap' }}>
                    <input 
                      type="text" 
                      placeholder="Operator callsign" 
                      value={operator}
                      onChange={(e) => setOperator(e.target.value)}
                      style={{ padding: '6px 10px', borderRadius: '4px', border: '1px solid #c7d2fe', fontSize: '13px' }}
                    />
                    <button 
                      className="diag-btn-primary" 
                      disabled={!selected || !operator.trim()}
                      onClick={() => {
                        if (selected && operator.trim()) approve(operator.trim(), selected);
                      }}
                      style={{ opacity: (!selected || !operator.trim()) ? 0.5 : 1 }}
                    >
                      Authorize & Uplink
                    </button>
                    <button 
                      className="diag-btn-danger-outline"
                      disabled={!operator.trim()}
                      onClick={() => {
                        if (operator.trim()) reject(operator.trim(), "Operator aborted from diagnostics view");
                      }}
                      style={{ opacity: !operator.trim() ? 0.5 : 1 }}
                    >
                      Decline All
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
