interface Props {
  values: number[];
  limit?: number;
  limitIsFloor?: boolean;
  width?: number;
  height?: number;
}

/**
 * A trend with its limit drawn on it.
 *
 * The limit line is the point of the component. A trace scaled only to its own
 * recent range looks equally dramatic whether the channel is drifting one degree
 * or ten, so without the limit an operator cannot tell "moving" from "nearly out
 * of bounds" - which is the only question that matters during an anomaly.
 */
export function Sparkline({
  values,
  limit,
  limitIsFloor = false,
  width = 240,
  height = 46,
}: Props) {
  if (values.length < 2) {
    return <div className="sparkline-empty">waiting for telemetry</div>;
  }

  const observed = [...values, ...(limit !== undefined ? [limit] : [])];
  const min = Math.min(...observed);
  const max = Math.max(...observed);
  const span = max - min || 1;
  const pad = span * 0.12;
  const lo = min - pad;
  const hi = max + pad;

  const x = (index: number) => (index / (values.length - 1)) * width;
  const y = (value: number) => height - ((value - lo) / (hi - lo)) * height;

  const path = values.map((value, index) => `${x(index)},${y(value)}`).join(" ");
  const latest = values[values.length - 1];

  const breaching =
    limit !== undefined && (limitIsFloor ? latest <= limit : latest >= limit);
  const near =
    limit !== undefined &&
    !breaching &&
    Math.abs(latest - limit) < Math.abs(limit) * 0.15;

  return (
    <svg
      className="sparkline"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="none"
      role="img"
      aria-label={`trend, latest ${latest.toFixed(2)}`}
    >
      {limit !== undefined && (
        <line
          x1={0}
          x2={width}
          y1={y(limit)}
          y2={y(limit)}
          className="sparkline-limit"
        />
      )}
      <polyline
        points={path}
        className={
          breaching
            ? "sparkline-trace breaching"
            : near
              ? "sparkline-trace near"
              : "sparkline-trace"
        }
      />
      <circle cx={x(values.length - 1)} cy={y(latest)} r={2.4} className="sparkline-head" />
    </svg>
  );
}
