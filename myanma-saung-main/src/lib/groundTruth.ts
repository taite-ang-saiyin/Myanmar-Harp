export const STRING_IDS = Array.from({ length: 16 }, (_, i) => i + 1);

export const EVENT_TYPES = {
  pluck: "Pluck",
  sympathetic: "Sympathetic vibration",
  touch_only: "Touch without pluck",
  mute: "Mute",
  uncertain: "Uncertain",
} as const;

export type EventType = keyof typeof EVENT_TYPES;

export type GroundTruthEvent = {
  id: string;
  type: EventType;
  stringId: number | null;
  startSec: number;
  endSec: number | null;
  touchEventIndex: number | null;
  notes: string;
};

export type GroundTruthFile = {
  version: 1;
  video: { name: string; bytes: number; durationSec: number; fps: number };
  events: GroundTruthEvent[];
};

export type Touch = { index: number; time: number };
export type Guide = { stringId: number; points: [number, number, number, number] };

const finiteTime = (x: unknown): x is number => typeof x === "number" && Number.isFinite(x) && x >= 0;
const isStringId = (x: unknown): x is number => typeof x === "number" && STRING_IDS.includes(x);

export function parseGroundTruth(text: string): GroundTruthFile {
  const data = JSON.parse(text) as GroundTruthFile;
  if (data?.version !== 1 || typeof data.video?.name !== "string" ||
      !finiteTime(data.video.bytes) || !finiteTime(data.video.durationSec) ||
      !Number.isFinite(data.video.fps) || data.video.fps < 1 || data.video.fps > 1000 ||
      !Array.isArray(data.events)) {
    throw new Error("Choose a ground truth JSON exported by this workspace.");
  }
  const ids = new Set<string>();
  const touchIndices = new Set<number>();
  for (const row of data.events) {
    const issue = validateEvent(row, data.video.durationSec);
    if (issue || ids.has(row.id) || (row.touchEventIndex !== null && touchIndices.has(row.touchEventIndex))) {
      throw new Error(issue || "The labeling file contains duplicate rows or touch references.");
    }
    ids.add(row.id);
    if (row.touchEventIndex !== null) touchIndices.add(row.touchEventIndex);
  }
  return data;
}

export function validateEvent(row: GroundTruthEvent, duration: number): string | null {
  if (!row || typeof row.id !== "string" ||
      !Object.prototype.hasOwnProperty.call(EVENT_TYPES, row.type) || typeof row.notes !== "string") {
    return "Choose a valid event type.";
  }
  if ((row.stringId === null && ["pluck", "sympathetic", "mute"].includes(row.type)) ||
      (row.stringId !== null && !isStringId(row.stringId))) {
    return "Choose a string from 1 to 16.";
  }
  if (!finiteTime(row.startSec) || row.startSec > duration + 0.001) {
    return "Mark a release or start time inside the video.";
  }
  if (row.endSec !== null && (!finiteTime(row.endSec) || row.endSec <= row.startSec || row.endSec > duration + 0.001)) {
    return "Mark a visible end after the start and within the video, or clear it.";
  }
  if (row.touchEventIndex !== null && (!Number.isInteger(row.touchEventIndex) || row.touchEventIndex < 0)) {
    return "Choose a valid touch event.";
  }
  return null;
}

export function parseTouches(text: string): { events: Touch[]; fps: number | null; frames: number | null } {
  const data = JSON.parse(text);
  if (!Array.isArray(data?.right_decision_events) || !data.right_decision_events.length) {
    throw new Error("Choose the analysis file ending in _right_decision_events.json.");
  }
  const events = data.right_decision_events.map((row: { time_sec: number }, index: number) => {
    if (!finiteTime(row?.time_sec)) throw new Error("The touch list contains an invalid time.");
    return { index, time: row.time_sec };
  });
  const fps = finiteTime(data.fps) && data.fps >= 1 && data.fps <= 1000 ? data.fps : null;
  const frames = Number.isInteger(data.frames_processed) && data.frames_processed > 0 ? data.frames_processed : null;
  return { events, fps, frames };
}

export function parseGuides(text: string): Map<number, Guide[]> {
  const frames = new Map<number, Guide[]>();
  for (const line of text.trim().split(/\r?\n/)) {
    if (!line.trim()) continue;
    const row = JSON.parse(line);
    if (!Number.isInteger(row?.frame_index) || row.frame_index < 0 || !Array.isArray(row.strings)) {
      throw new Error("Choose the analysis file ending in _strings_by_frame.jsonl.");
    }
    const guides: Guide[] = [];
    for (const [stringId, ...points] of row.strings) {
      if (isStringId(stringId) && points.length === 4 &&
          points.every((p) => typeof p === "number" && Number.isFinite(p))) {
        guides.push({ stringId, points: points as Guide["points"] });
      }
    }
    frames.set(row.frame_index, guides);
  }
  if (![...frames.values()].some((guides) => guides.length > 0)) {
    throw new Error("No string positions were found in the guide.");
  }
  return frames;
}

export function nearestGuide(guides: Guide[], x: number, y: number, maxDistance: number): number | null {
  let closest = maxDistance ** 2;
  let stringId = null;
  for (const guide of guides) {
    const [x0, y0, x1, y1] = guide.points;
    const dx = x1 - x0;
    const dy = y1 - y0;
    const length = dx ** 2 + dy ** 2;
    if (!length) continue;
    const t = Math.max(0, Math.min(1, ((x - x0) * dx + (y - y0) * dy) / length));
    const distance = (x - x0 - t * dx) ** 2 + (y - y0 - t * dy) ** 2;
    if (distance < closest) {
      closest = distance;
      stringId = guide.stringId;
    }
  }
  return stringId;
}

function csv(rows: (string | number | null)[][]) {
  return rows.map((row) => row.map((value) => {
    const cell = String(value ?? "");
    return /[",\r\n]/.test(cell) ? '"' + cell.replace(/"/g, '""') + '"' : cell;
  }).join(",")).join("\r\n") + "\r\n";
}

export function timelineCsv(events: GroundTruthEvent[]): string {
  return csv([
    ["id", "event_type", "string_id", "start_sec", "end_sec", "touch_event_index", "notes"],
    ...events.map((e) => [
      e.id, e.type, e.stringId, e.startSec, e.endSec, e.touchEventIndex,
      /^[=+\-@\t\r]/.test(e.notes) ? "'" + e.notes : e.notes,
    ]),
  ]);
}

export function touchLabels(events: GroundTruthEvent[]): [number, number][] {
  return events.flatMap<[number, number]>((e) => {
    if (e.touchEventIndex === null) return [];
    if (e.type === "pluck" && e.stringId !== null) return [[e.touchEventIndex, e.stringId]];
    if (e.type === "touch_only" || e.type === "mute") return [[e.touchEventIndex, 0]];
    return [];
  }).sort((a, b) => a[0] - b[0]);
}

export function touchCsv(events: GroundTruthEvent[]): string {
  return csv([["event_index", "plucked_string"], ...touchLabels(events)]);
}
