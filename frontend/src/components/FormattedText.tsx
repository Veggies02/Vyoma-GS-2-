import React from "react";

interface Props {
  text: string;
  className?: string;
}

// Prettifies ontology IDs and commands (e.g. RC_ECLIPSE_POWER_DEFICIT -> eclipse power deficit)
function prettyText(text: string): React.ReactNode {
  // Regex to match uppercase constants with underscores like RC_SOMETHING, HEATER_DUTY_REDUCE, etc.
  const regex = /([A-Z0-9_]+_[A-Z0-9_]+)/g;
  
  const parts = text.split(regex);
  return parts.map((part, i) => {
    if (part.match(/^[A-Z0-9_]+_[A-Z0-9_]+$/) && part !== "VYOMA_1A") {
      const prettified = part
        .replace(/^(RC_|M_|S_)/, "")
        .replace(/_/g, " ")
        .toLowerCase();
      return <strong key={i} className="pretty-constant" style={{ fontWeight: 600 }}>{prettified}</strong>;
    }
    return part;
  });
}

export function FormattedText({ text, className = "" }: Props) {
  const lines = text.split('\n').filter(line => line.trim() !== '');

  return (
    <ul className={`formatted-text ${className}`} style={{ paddingLeft: '1.2rem', margin: '0.5rem 0', listStyleType: 'disc' }}>
      {lines.map((line, index) => {
        // Remove leading bullet if it exists
        const cleanLine = line.replace(/^[•\-\*]\s*/, '');
        
        // Match label like "Finding:", "Objective:", etc.
        const colonIndex = cleanLine.indexOf(':');
        
        if (colonIndex !== -1 && colonIndex < 30) {
          const label = cleanLine.substring(0, colonIndex + 1);
          const rest = cleanLine.substring(colonIndex + 1);
          return (
            <li key={index} style={{ marginBottom: '0.25rem', lineHeight: '1.4' }}>
              <strong style={{ fontWeight: 600 }}>{label}</strong>{prettyText(rest)}
            </li>
          );
        }
        
        return <li key={index} style={{ marginBottom: '0.25rem', lineHeight: '1.4' }}>{prettyText(cleanLine)}</li>;
      })}
    </ul>
  );
}
