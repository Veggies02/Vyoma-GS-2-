import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type {
  EarlyWarningEvent,
  EventLogEntry,
  Fault,
  Health,
  MissionState,
  RunbookRow,
  TelemetryChannels,
  TelemetryUpdate,
  WsMessage,
} from "./types";

const HISTORY_LENGTH = 120;
const RECONNECT_DELAY_MS = 2000;

export interface Series {
  battery_voltage: number[];
  battery_temp: number[];
  attitude_error: number[];
  comms_snr: number[];
  solar_current: number[];
  reaction_wheel_rpm: number[];
}

const emptySeries = (): Series => ({
  battery_voltage: [],
  battery_temp: [],
  attitude_error: [],
  comms_snr: [],
  solar_current: [],
  reaction_wheel_rpm: [],
});

/**
 * One hook holding everything the console shows.
 *
 * Telemetry arrives over the WebSocket, because a second of latency is visible on
 * a live trend. The incident state is re-fetched from /api/state whenever a
 * pipeline event arrives rather than being reconstructed from the event stream:
 * the backend already holds the authoritative state, and a client that rebuilt it
 * from events would drift out of agreement with the server about what the operator
 * is being asked to approve. That is not a disagreement worth risking on the one
 * screen that can authorise a command.
 */
export function useMission() {
  const [telemetry, setTelemetry] = useState<TelemetryUpdate | null>(null);
  const [series, setSeries] = useState<Series>(emptySeries);
  const [events, setEvents] = useState<EventLogEntry[]>([]);
  const [warning, setWarning] = useState<EarlyWarningEvent | null>(null);
  const [state, setState] = useState<MissionState | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [faults, setFaults] = useState<Fault[]>([]);
  const [runbooks, setRunbooks] = useState<RunbookRow[]>([]);
  const [connected, setConnected] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const socketRef = useRef<WebSocket | null>(null);
  const reconnectRef = useRef<number | null>(null);

  const refresh = useCallback(async () => {
    try {
      const [nextState, nextHealth, nextRunbooks] = await Promise.all([
        api.state(),
        api.health(),
        api.runbooks(),
      ]);
      setState(nextState);
      setHealth(nextHealth);
      setRunbooks(nextRunbooks);
      setError(null);
    } catch (exception) {
      setError((exception as Error).message);
    }
  }, []);

  useEffect(() => {
    api.faults().then(setFaults).catch(() => setFaults([]));
    refresh();
  }, [refresh]);

  useEffect(() => {
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      const protocol = window.location.protocol === "https:" ? "wss" : "ws";
      const socket = new WebSocket(`${protocol}://${window.location.host}/ws`);
      socketRef.current = socket;

      socket.onopen = () => setConnected(true);

      socket.onclose = () => {
        setConnected(false);
        // Retried rather than surfaced as a fatal error: a dropped socket during an
        // anomaly must not leave the console blank while the backend is still running.
        reconnectRef.current = window.setTimeout(connect, RECONNECT_DELAY_MS);
      };

      socket.onmessage = (raw) => {
        const message = JSON.parse(raw.data) as WsMessage;

        switch (message.type) {
          case "TELEMETRY_UPDATE": {
            setTelemetry(message);
            setSeries((previous) => append(previous, message.channels));
            break;
          }
          case "EVENT_LOG": {
            setEvents((previous) => [message, ...previous].slice(0, 60));
            break;
          }
          case "EARLY_WARNING": {
            setWarning(message);
            break;
          }
          case "AGENT_STATUS":
          case "APPROVAL_REQUIRED":
          case "EXECUTION_STEP":
          case "INCIDENT_CLOSED": {
            setWarning(null);
            refresh();
            break;
          }
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (reconnectRef.current) window.clearTimeout(reconnectRef.current);
      socketRef.current?.close();
    };
  }, [refresh]);

  const inject = useCallback(
    async (fault: string) => {
      try {
        const result = await api.inject(fault);
        if (!result.detected && result.detail) setError(result.detail);
        await refresh();
      } catch (exception) {
        setError((exception as Error).message);
      }
    },
    [refresh],
  );

  const approve = useCallback(
    async (operator: string, optionId: string) => {
      try {
        await api.approve(operator, optionId);
        setError(null);
      } catch (exception) {
        setError((exception as Error).message);
      }
      await refresh();
    },
    [refresh],
  );

  const reject = useCallback(
    async (operator: string, reason: string) => {
      try {
        await api.reject(operator, reason);
        setError(null);
      } catch (exception) {
        setError((exception as Error).message);
      }
      await refresh();
    },
    [refresh],
  );

  const reset = useCallback(async () => {
    try {
      await api.reset();
      setEvents([]);
      setSeries(emptySeries());
      setWarning(null);
      setError(null);
    } catch (exception) {
      setError((exception as Error).message);
    }
    await refresh();
  }, [refresh]);

  return {
    telemetry,
    series,
    events,
    warning,
    state,
    health,
    faults,
    runbooks,
    connected,
    error,
    dismissError: () => setError(null),
    inject,
    approve,
    reject,
    reset,
    refresh,
  };
}

function append(previous: Series, channels: TelemetryChannels): Series {
  const push = (values: number[], value: number) =>
    [...values, value].slice(-HISTORY_LENGTH);
  return {
    battery_voltage: push(previous.battery_voltage, channels.battery_voltage),
    battery_temp: push(previous.battery_temp, channels.battery_temp),
    attitude_error: push(previous.attitude_error, channels.attitude_error),
    comms_snr: push(previous.comms_snr, channels.comms_snr),
    solar_current: push(previous.solar_current, channels.solar_current),
    reaction_wheel_rpm: push(previous.reaction_wheel_rpm, channels.reaction_wheel_rpm),
  };
}
