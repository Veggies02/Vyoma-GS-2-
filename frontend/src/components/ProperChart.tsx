import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine
} from "recharts";

interface Props {
  values: number[];
  limit?: number;
  limitIsFloor?: boolean;
  unit: string;
}

export function ProperChart({ values, limit, unit }: Props) {
  if (values.length < 2) {
    return <div className="sparkline-empty" style={{height: 200}}>waiting for telemetry</div>;
  }

  const data = values.map((val, idx) => ({ time: idx, value: val }));
  
  const observed = [...values, ...(limit !== undefined ? [limit] : [])];
  const min = Math.min(...observed);
  const max = Math.max(...observed);
  const pad = (max - min) * 0.1 || 1;

  return (
    <div style={{ width: "100%", height: 220, marginTop: "16px", marginBottom: "8px" }} onClick={(e) => e.stopPropagation()}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 10, right: 10, bottom: 5, left: -20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--line)" />
          <XAxis 
            dataKey="time" 
            tick={{ fill: 'var(--muted)', fontSize: 11 }} 
            tickFormatter={(val) => `t-${values.length - val}`}
            tickLine={false}
            axisLine={false}
          />
          <YAxis 
            domain={[min - pad, max + pad]}
            tick={{ fill: 'var(--muted)', fontSize: 11 }}
            tickFormatter={(val) => val.toFixed(1)}
            tickLine={false}
            axisLine={false}
            width={60}
          />
          <Tooltip 
            contentStyle={{ backgroundColor: 'var(--panel)', border: '1px solid var(--line)', borderRadius: '8px', color: 'var(--text)' }}
            itemStyle={{ color: 'var(--accent)', fontWeight: 600 }}
            labelStyle={{ color: 'var(--muted)', fontSize: 12, marginBottom: 4 }}
            formatter={(value) => [`${Number(value ?? 0).toFixed(2)} ${unit}`, "Value"]}
            labelFormatter={(label) => `Time: t-${values.length - Number(label ?? 0)}`}
            animationDuration={150}
          />
          {limit !== undefined && (
            <ReferenceLine 
              y={limit} 
              stroke="var(--danger)" 
              strokeDasharray="4 4" 
            />
          )}
          <Line 
            type="monotone" 
            dataKey="value" 
            stroke="var(--accent)" 
            strokeWidth={2.5}
            dot={false}
            activeDot={{ r: 5, fill: 'var(--panel)', stroke: 'var(--accent)', strokeWidth: 2 }} 
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
