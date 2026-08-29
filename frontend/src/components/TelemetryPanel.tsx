import { useState } from "react";
import { Sparkline } from "./Sparkline";
import { ProperChart } from "./ProperChart";
import type { Series } from "../useMission";
import type { EarlyWarningEvent, TelemetryUpdate } from "../types";

// The limits the twin and ARES enforce, restated here for the display only. They
// match config.py; the dashboard never decides whether something is in limits, it
// only draws where the line is.
const CHANNELS = [
  { key: "battery_temp", label: "Battery temperature", unit: "\u00b0C", limit: 35.0, floor: false, digits: 2 },
  { key: "battery_voltage", label: "Bus voltage", unit: "V", limit: 23.5, floor: true, digits: 2 },
  { key: "attitude_error", label: "Pointing error", unit: "\u00b0", limit: 0.5, floor: false, digits: 3 },
  { key: "reaction_wheel_rpm", label: "Wheel speed", unit: "rpm", limit: 6000, floor: false, digits: 0 },
  { key: "comms_snr", label: "Downlink margin", unit: "dB", limit: 6.0, floor: true, digits: 2 },
  { key: "solar_current", label: "Array current", unit: "A", limit: undefined, floor: false, digits: 2 },
] as const;

interface Props {
  telemetry: TelemetryUpdate | null;
  series: Series;
  warning: EarlyWarningEvent | null;
  eclipse: boolean;
}

export function TelemetryPanel({ telemetry, series, warning, eclipse }: Props) {
  const [expandedChannel, setExpandedChannel] = useState<string | null>(null);

  return (
    <section className="panel">
      <header className="panel-head">
        <h2>Telemetry</h2>
        <div className="panel-head-meta">
          {eclipse ? (
            <span className="chip chip-eclipse">eclipse</span>
          ) : (
            <span className="chip chip-sunlit">sunlit</span>
          )}
          <span className="muted mono">{telemetry?.timestamp ?? "--"}</span>
        </div>
      </header>

      {warning && (
        <div className="early-warning">
          <span className="early-warning-badge">Early warning</span>
          {warning.channel.replace(/_/g, " ")} is projected to reach its limit in {formatEta(warning.eta_seconds)}. Nothing is out of bounds yet.
        </div>
      )}

      <div className="channel-grid">
        {CHANNELS.map((channel) => {
          const values = series[channel.key];
          const latest = telemetry?.channels[channel.key];
          const breaching =
            latest !== undefined &&
            channel.limit !== undefined &&
            (channel.floor ? latest <= channel.limit : latest >= channel.limit);

          const isExpanded = expandedChannel === channel.key;
          let className = "channel";
          if (breaching) className += " breaching";
          if (isExpanded) className += " expanded";

          return (
            <article 
              key={channel.key} 
              className={className}
              onClick={() => setExpandedChannel(isExpanded ? null : channel.key)}
              style={{ cursor: 'pointer', transition: 'all 0.3s ease' }}
            >
              <div className="channel-label">{channel.label}</div>
              <div className="channel-value mono">
                {latest !== undefined ? latest.toFixed(channel.digits) : "--"}
                <span className="channel-unit">{channel.unit}</span>
              </div>
              <div className="channel-bottom">
                <div className="channel-limit muted">
                  {channel.limit !== undefined
                    ? `${channel.floor ? "min" : "max"} ${channel.limit}${channel.unit}`
                    : "no hard limit"}
                </div>
                {isExpanded ? (
                  <ProperChart
                    values={values}
                    limit={channel.limit}
                    limitIsFloor={channel.floor}
                    unit={channel.unit}
                  />
                ) : (
                  <Sparkline
                    values={values}
                    limit={channel.limit}
                    limitIsFloor={channel.floor}
                  />
                )}
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}

function formatEta(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`;
  return `${Math.round(seconds / 60)} min`;
}
