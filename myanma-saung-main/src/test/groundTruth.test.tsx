import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import GroundTruth from "@/pages/GroundTruth";
import { nearestGuide, parseGuides, parseGroundTruth, timelineCsv, touchCsv, type GroundTruthEvent } from "@/lib/groundTruth";

const pluck: GroundTruthEvent = {
  id: "release", type: "pluck", stringId: 7, startSec: 2.133, endSec: 3.1, touchEventIndex: 8, notes: 'Seen, "clear"',
};

afterEach(() => {
  localStorage.clear();
  vi.restoreAllMocks();
});

describe("ground truth export", () => {
  it("keeps independent vibration intervals and exports eligible touch labels only", () => {
    const events: GroundTruthEvent[] = [
      pluck,
      { ...pluck, id: "adjacent", type: "sympathetic", touchEventIndex: 4 },
      { ...pluck, id: "contact", type: "touch_only", stringId: null, touchEventIndex: 2 },
      { ...pluck, id: "hidden", type: "uncertain", stringId: null, touchEventIndex: 3 },
      { ...pluck, id: "manual", touchEventIndex: null },
    ];
    expect(touchCsv(events)).toBe("event_index,plucked_string\r\n2,0\r\n8,7\r\n");
    expect(timelineCsv(events)).toContain('release,pluck,7,2.133,3.1,8,"Seen, ""clear"""');
    expect(timelineCsv(events)).toContain("adjacent,sympathetic");
    const file = { version: 1, video: { name: "harp.mp4", bytes: 1234, fps: 30, durationSec: 12 }, events };
    expect(parseGroundTruth(JSON.stringify(file))).toEqual(file);
    expect(() => parseGroundTruth(JSON.stringify({ ...file, events: [pluck, { ...pluck, endSec: 2 }] }))).toThrow();
  });

  it("selects the closest string segment from a frame guide", () => {
    const frames = parseGuides('{"frame_index":60,"strings":[[2,0,10,100,10],[3,0,20,100,20]]}\n');
    expect(nearestGuide(frames.get(60)!, 30, 17, 10)).toBe(3);
    expect(nearestGuide(frames.get(60)!, 150, 20, 10)).toBeNull();
  });
});

it("labels a touch at a manually chosen release, saves it and restores it on reopening", async () => {
  Object.defineProperty(URL, "createObjectURL", { configurable: true, value: vi.fn(() => "blob:test") });
  Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  const { container, unmount } = render(<MemoryRouter><GroundTruth /></MemoryRouter>);
  const file = new File(["video"], "harp.mp4", { type: "video/mp4" });
  fireEvent.change(screen.getByLabelText("Open video"), { target: { files: [file] } });
  const video = await waitFor(() => {
    const element = container.querySelector("video");
    expect(element).toBeInTheDocument();
    return element!;
  });
  Object.defineProperty(video, "duration", { value: 4 });
  fireEvent.loadedMetadata(video);
  const touches = new File(["touch data"], "take_right_decision_events.json");
  Object.defineProperty(touches, "text", {
    value: async () => JSON.stringify({ fps: 30, frames_processed: 120, right_decision_events: [{ time_sec: 1.9 }] }),
  });
  fireEvent.change(screen.getByLabelText("Load touch timestamps"), { target: { files: [touches] } });
  await screen.findByText("#0 · 1.900 s");
  fireEvent.click(screen.getByRole("button", { name: "Next touch" }));
  fireEvent.click(screen.getByRole("button", { name: "String 7" }));
  fireEvent.change(screen.getByLabelText("Video position"), { target: { value: "2.133" } });
  fireEvent.click(screen.getByRole("button", { name: "Mark start" }));
  fireEvent.change(screen.getByLabelText("Video position"), { target: { value: "3.1" } });
  fireEvent.click(screen.getByRole("button", { name: "Mark end" }));
  fireEvent.click(screen.getByRole("button", { name: "Save annotation" }));
  expect(screen.getByRole("button", { name: "Export touch labels (1)" })).toBeEnabled();
  const saved = parseGroundTruth(localStorage.getItem("harp:ground-truth:harp.mp4:5")!);
  expect(saved.events[0]).toMatchObject({ type: "pluck", stringId: 7, startSec: 2.133, endSec: 3.1, touchEventIndex: 0 });

  unmount();
  render(<MemoryRouter><GroundTruth /></MemoryRouter>);
  fireEvent.change(screen.getByLabelText("Open video"), { target: { files: [file] } });
  expect(await screen.findByText("Saved annotations restored for this video.")).toBeInTheDocument();
  expect(screen.getByText("3.100 s")).toBeInTheDocument();
});
