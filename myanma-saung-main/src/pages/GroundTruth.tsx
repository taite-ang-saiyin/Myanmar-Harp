import { useEffect, useRef, useState, type ChangeEvent, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, ChevronLeft, ChevronRight, Film, FolderOpen, Pause, Play } from "lucide-react";
import WorkspaceBackground from "@/components/WorkspaceBackground";
import SiteNav from "@/components/SiteNav";
import {
  EVENT_TYPES, STRING_IDS, nearestGuide, parseGroundTruth, parseGuides, parseTouches,
  timelineCsv, touchCsv, touchLabels, validateEvent,
  type EventType, type GroundTruthEvent, type GroundTruthFile, type Guide, type Touch,
} from "@/lib/groundTruth";

const button = "inline-flex min-h-10 items-center justify-center gap-1.5 rounded-full border border-primary/15 bg-white/50 px-3.5 py-2 text-sm font-medium text-foreground shadow-sm transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50";
const primary = "button-primary disabled:cursor-not-allowed disabled:opacity-50";
const input = "min-w-0 rounded-xl border border-primary/15 bg-white/60 px-3 py-2 text-sm text-foreground focus:bg-white focus:outline-none focus:ring-2 focus:ring-ring/50";
const card = "glass-strong min-w-0 rounded-3xl";
const keycap = "inline-block min-w-6 rounded-md border border-primary/15 bg-white/60 px-1.5 py-0.5 text-center font-sans font-medium text-foreground";
const initialDraft = { type: "pluck" as EventType, stringId: null as number | null, startSec: null as number | null,
  endSec: null as number | null, touchEventIndex: null as number | null, notes: "" };

const roundTime = (time: number) => Math.round(time * 1000) / 1000;
const seconds = (time: number) => time.toFixed(3) + " s";
const stringName = (id: number) => String(id).padStart(2, "0");
const storageKey = (file: File) => "harp:ground-truth:" + file.name + ":" + file.size;

function download(filename: string, content: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function FilePicker({ id, accept, onChange, disabled, className = button, children }: {
  id: string;
  accept: string;
  onChange: (event: ChangeEvent<HTMLInputElement>) => void;
  disabled?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div>
      <input id={id} type="file" accept={accept} className="peer sr-only" disabled={disabled} onChange={onChange} />
      <label htmlFor={id} className={className +
        " cursor-pointer peer-disabled:cursor-not-allowed peer-disabled:opacity-50 peer-focus-visible:ring-2 peer-focus-visible:ring-ring peer-focus-visible:ring-offset-2"}>
        {children}
      </label>
    </div>
  );
}

export default function GroundTruth() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const guideRef = useRef<HTMLCanvasElement>(null);
  const currentFileRef = useRef<File | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState("");
  const [media, setMedia] = useState({ duration: 0, width: 0, height: 0 });
  const [fps, setFps] = useState(30);
  const [time, setTime] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [guides, setGuides] = useState<Map<number, Guide[]> | null>(null);
  const [showGuides, setShowGuides] = useState(true);
  const [touches, setTouches] = useState<Touch[]>([]);
  const [events, setEvents] = useState<GroundTruthEvent[]>([]);
  const [draft, setDraft] = useState(initialDraft);
  const [editing, setEditing] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [status, setStatus] = useState("");
  const [removeId, setRemoveId] = useState<string | null>(null);
  const ready = Boolean(file && media.duration);
  const frame = Math.round(time * fps);
  const currentGuides = showGuides ? guides?.get(frame) : undefined;
  const benchmarkRows = touchLabels(events).length;

  useEffect(() => {
    if (!file) return;
    const url = URL.createObjectURL(file);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    const video = videoRef.current;
    if (!video || typeof video.requestVideoFrameCallback !== "function") return;
    let id: number;
    const onFrame: VideoFrameRequestCallback = (_now, metadata) => {
      setTime(metadata.mediaTime);
      id = video.requestVideoFrameCallback(onFrame);
    };
    id = video.requestVideoFrameCallback(onFrame);
    return () => video.cancelVideoFrameCallback(id);
  }, [videoUrl]);

  useEffect(() => {
    const canvas = guideRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!currentGuides) return;
    const scale = Math.max(0.6, media.width / 950);
    ctx.font = "bold " + Math.round(13 * scale) + "px system-ui";
    ctx.textBaseline = "middle";
    ctx.lineCap = "round";
    for (const { stringId, points: [x0, y0, x1, y1] } of currentGuides) {
      const selected = draft.stringId === stringId;
      ctx.strokeStyle = selected ? "#fbd980" : "rgba(79, 221, 206, .72)";
      ctx.lineWidth = (selected ? 2.7 : 1.35) * scale;
      ctx.beginPath();
      ctx.moveTo(x0, y0);
      ctx.lineTo(x1, y1);
      ctx.stroke();
      const x = Math.min(canvas.width - 24 * scale, Math.max(2, x1 + 3 * scale));
      const y = Math.min(canvas.height - 8 * scale, Math.max(8 * scale, y1));
      ctx.fillStyle = "rgba(7, 18, 28, .92)";
      ctx.fillRect(x, y - 7 * scale, 20 * scale, 14 * scale);
      ctx.fillStyle = selected ? "#fbd980" : "#99f6e4";
      ctx.fillText(stringName(stringId), x + 2 * scale, y);
    }
  }, [currentGuides, draft.stringId, media.width, media.height]);

  function resetDraft() {
    setDraft(initialDraft);
    setEditing(null);
    setError("");
  }

  function openVideo(e: ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0];
    e.target.value = "";
    if (!chosen) return;
    currentFileRef.current = chosen;
    setFile(chosen);
    setMedia({ duration: 0, width: 0, height: 0 });
    setTime(0);
    setPlaying(false);
    setRate(1);
    setFps(30);
    setGuides(null);
    setShowGuides(true);
    setTouches([]);
    setEvents([]);
    setRemoveId(null);
    resetDraft();
    setStatus("");
    try {
      const raw = localStorage.getItem(storageKey(chosen));
      if (raw) {
        const saved = parseGroundTruth(raw);
        setEvents(saved.events);
        setFps(saved.video.fps);
        setStatus("Saved annotations restored for this video.");
      }
    } catch {
      setStatus("The browser draft could not be restored. You can import a JSON backup.");
    }
  }

  function snapshot(rows: GroundTruthEvent[], frameRate = fps): GroundTruthFile {
    return { version: 1, video: { name: file.name, bytes: file.size, durationSec: media.duration, fps: frameRate }, events: rows };
  }

  function persist(rows: GroundTruthEvent[], frameRate = fps) {
    const sorted = [...rows].sort((a, b) => a.startSec - b.startSec);
    setEvents(sorted);
    try {
      localStorage.setItem(storageKey(file), JSON.stringify(snapshot(sorted, frameRate)));
    } catch {
      setError("The browser could not save this draft. Export JSON before closing the page.");
    }
  }

  function seek(target: number) {
    const video = videoRef.current;
    if (!video || !media.duration) return;
    video.pause();
    const next = Math.min(media.duration, Math.max(0, target));
    video.currentTime = next;
    setTime(next);
  }

  function step(delta: number) {
    seek((Math.round((videoRef.current?.currentTime ?? time) * fps) + delta) / fps);
  }

  async function togglePlayback() {
    const video = videoRef.current;
    if (!video) return;
    if (!video.paused) {
      video.pause();
      return;
    }
    try {
      video.playbackRate = rate;
      await video.play();
    } catch {
      setError("The browser could not play this clip. Try an MP4 encoded as H.264.");
    }
  }

  function mark(which: "startSec" | "endSec") {
    if (!ready) return;
    const video = videoRef.current;
    video?.pause();
    setDraft((current) => ({ ...current, [which]: roundTime(video?.currentTime ?? time) }));
    setError("");
  }

  useEffect(() => {
    function keydown(event: KeyboardEvent) {
      const target = event.target as HTMLElement;
      if (!ready || target.closest("input, textarea, select, button, a, [contenteditable]") ||
          event.ctrlKey || event.metaKey || event.altKey) return;
      const key = event.key.toLowerCase();
      if (![" ", "arrowleft", "arrowright", "i", "o"].includes(key)) return;
      event.preventDefault();
      if (key === " ") void togglePlayback();
      if (key === "arrowleft" || key === "arrowright") step(key === "arrowleft" ? -1 : 1);
      if (key === "i" || key === "o") mark(key === "i" ? "startSec" : "endSec");
    }
    window.addEventListener("keydown", keydown);
    return () => window.removeEventListener("keydown", keydown);
  });

  function edit(row: GroundTruthEvent) {
    setDraft({ type: row.type, stringId: row.stringId, startSec: row.startSec, endSec: row.endSec,
      touchEventIndex: row.touchEventIndex, notes: row.notes });
    setEditing(row.id);
    setError("");
    seek(row.startSec);
  }

  function goToTouch(index: number) {
    const item = touches[index];
    if (!item) return;
    const existing = events.find((row) => row.touchEventIndex === item.index);
    if (existing) {
      edit(existing);
      return;
    }
    resetDraft();
    setDraft({ ...initialDraft, touchEventIndex: item.index });
    seek(item.time);
  }

  function save() {
    if (!ready || draft.startSec === null) {
      setError("Mark a release or start before saving.");
      return;
    }
    const row: GroundTruthEvent = { ...draft, id: editing ?? crypto.randomUUID(), startSec: draft.startSec };
    const issue = validateEvent(row, media.duration);
    if (issue) {
      setError(issue);
      return;
    }
    if (row.touchEventIndex !== null && events.some((item) => item.id !== row.id && item.touchEventIndex === row.touchEventIndex)) {
      setError("That touch already has a label. Edit the existing annotation or detach this one.");
      return;
    }
    resetDraft();
    persist([...events.filter((item) => item.id !== row.id), row]);
    setStatus("Annotation saved.");
  }

  async function loadFile(e: ChangeEvent<HTMLInputElement>, kind: "guide" | "touch" | "labels") {
    const selected = e.target.files?.[0];
    e.target.value = "";
    if (!selected || !ready) return;
    try {
      const text = await selected.text();
      if (currentFileRef.current !== file) return;
      setError("");
      if (kind === "guide") {
        const data = parseGuides(text);
        setGuides(data);
        setShowGuides(true);
        setStatus("String guides loaded.");
      } else if (kind === "touch") {
        const data = parseTouches(text);
        if (data.events.some((item) => item.time > media.duration + 0.05) ||
            (data.frames && data.fps && Math.abs(data.frames / data.fps - media.duration) > 0.20)) {
          throw new Error("These touch timestamps do not match the video duration.");
        }
        setTouches(data.events);
        if (data.fps) {
          setFps(data.fps);
          if (events.length) persist(events, data.fps);
        }
        setStatus(data.events.length + " touch timestamps loaded. Tracker picks are hidden.");
      } else {
        const data = parseGroundTruth(text);
        if (data.video.name !== file.name || data.video.bytes !== file.size ||
            Math.abs(data.video.durationSec - media.duration) > 0.05) {
          throw new Error("This labeling file belongs to a different video. Open the original file first.");
        }
        const imported = data.events.filter((row) => !events.some((existing) => existing.id === row.id ||
          (row.touchEventIndex !== null && existing.touchEventIndex === row.touchEventIndex)));
        setFps(data.video.fps);
        persist([...events, ...imported], data.video.fps);
        setStatus(imported.length + " annotations imported. Existing annotations take precedence.");
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "This file could not be read.");
    }
  }

  const baseName = file?.name.replace(/\.[^.]+$/, "") ?? "harp";
  const videoPicker = (
    <FilePicker id="ground-truth-video" accept="video/*,.mp4,.mov,.webm" className={primary} onChange={openVideo}>
      <FolderOpen size={17} /> {file ? "Open another video" : "Open video"}
    </FilePicker>
  );

  return (
    <div className="relative min-h-screen">
      <WorkspaceBackground />
      <SiteNav />
      <main className="relative z-10 mx-auto max-w-7xl space-y-5 px-4 pb-16 pt-[104px] sm:px-6 md:pt-32">
        <header data-reveal="entry" className="flex flex-wrap items-center justify-between gap-4 pb-1">
          <div>
            <Link to="/analyzer" className="mb-3 inline-flex items-center gap-2 text-sm font-medium text-muted-foreground transition-colors hover:text-foreground">
              <ArrowLeft size={16} /> Back to analyzer
            </Link>
            <h1 className="font-display text-4xl font-medium tracking-tight sm:text-5xl">String vibration labels</h1>
            <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">Mark the strings you see vibrating. Choose “Uncertain” if the string or release is hidden.</p>
          </div>
          {file && videoPicker}
        </header>

        <div role="status" className={status ? "glass rounded-2xl px-4 py-3 text-sm" : "sr-only"}>{status}</div>
        {error && <p role="alert" className="rounded-2xl border border-amber-700/25 bg-amber-50/90 px-4 py-3 text-sm text-amber-950">{error}</p>}
        <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_368px]">
          <section data-reveal="entry" className={"glass min-w-0 overflow-hidden rounded-3xl" + (file ? "" : " flex flex-col self-stretch")} aria-label="Video player">
            {file && <div className="flex flex-wrap items-center justify-between gap-2 px-5 py-4 text-sm">
              <p className="break-all font-medium">{file.name}</p>
              {ready && <p className="font-mono text-xs text-muted-foreground">{media.width} × {media.height} · {seconds(media.duration)}</p>}
            </div>}
            {videoUrl ? (
              <div className="relative bg-black" style={{ aspectRatio: media.width ? media.width / media.height : 16 / 9 }}>
                <video ref={videoRef} src={videoUrl} playsInline preload="metadata" className="absolute inset-0 h-full w-full"
                  onLoadedMetadata={(e) => {
                    const v = e.currentTarget;
                    setMedia({ duration: Number.isFinite(v.duration) ? v.duration : 0, width: v.videoWidth, height: v.videoHeight });
                  }}
                  onTimeUpdate={(e) => { if (typeof e.currentTarget.requestVideoFrameCallback !== "function") setTime(e.currentTarget.currentTime); }}
                  onSeeked={(e) => setTime(e.currentTarget.currentTime)}
                  onPlay={() => setPlaying(true)}
                  onPause={() => setPlaying(false)}
                  onEnded={() => setPlaying(false)}
                  onError={() => setError("The browser could not open this clip. Try MP4 (H.264) or WebM.")}
                />
                <canvas ref={guideRef} width={media.width} height={media.height} aria-hidden="true"
                  className={"absolute inset-0 h-full w-full " + (currentGuides?.length ? "cursor-crosshair" : "pointer-events-none")}
                  onClick={(e) => {
                    if (!currentGuides?.length) return;
                    const bounds = e.currentTarget.getBoundingClientRect();
                    const scale = media.width / bounds.width;
                    const id = nearestGuide(currentGuides, (e.clientX - bounds.left) * scale,
                      (e.clientY - bounds.top) * media.height / bounds.height, 12 * scale);
                    if (id !== null) setDraft((current) => ({ ...current, stringId: id }));
                  }}
                />
              </div>
            ) : !file && <div className="m-3 flex min-h-72 flex-1 flex-col items-center justify-center gap-5 rounded-2xl border border-dashed border-primary/25 bg-white/25 px-4 py-10 text-center sm:min-h-80">
              <span className="glass-strong grid h-16 w-16 place-items-center rounded-2xl text-primary"><Film size={28} strokeWidth={1.5} /></span>
              <div>
                <h2 className="font-display text-2xl font-medium tracking-tight sm:text-3xl">Open a performance video</h2>
                <p className="mt-2 text-sm text-muted-foreground">Choose an MP4, MOV or WebM file to start labeling.</p>
              </div>
              {videoPicker}
            </div>}
            {file && <div className="space-y-4 px-4 py-4 sm:px-5">
              <label className="sr-only" htmlFor="playhead">Video position</label>
              <input id="playhead" type="range" className="block w-full cursor-pointer accent-primary" min={0} max={media.duration || 1}
                step="0.001" value={time} disabled={!ready} onChange={(e) => seek(Number(e.target.value))} />
              <div className="flex flex-wrap items-center gap-2">
                <button type="button" className={button} disabled={!ready} onClick={() => void togglePlayback()}>
                  {playing ? <Pause size={15} /> : <Play size={15} />} {playing ? "Pause" : "Play"}
                </button>
                <button type="button" className={button} disabled={!ready} onClick={() => step(-1)} aria-label="Previous frame"><ChevronLeft size={16} /> Frame</button>
                <button type="button" className={button} disabled={!ready} onClick={() => step(1)} aria-label="Next frame">Frame <ChevronRight size={16} /></button>
                <label className="inline-flex items-center gap-2 text-xs text-muted-foreground">Speed
                  <select aria-label="Playback speed" value={rate} className={input + " py-1.5"} onChange={(e) => {
                    const value = Number(e.target.value);
                    setRate(value);
                    if (videoRef.current) videoRef.current.playbackRate = value;
                  }}>
                    {[0.25, 0.5, 1, 1.5].map((speed) => <option key={speed} value={speed}>{speed}×</option>)}
                  </select>
                </label>
                <span className="ml-auto font-mono text-xs text-primary">{seconds(time)} · Frame {frame}</span>
              </div>
              <div className="flex flex-wrap items-center gap-2 border-t border-primary/10 pt-4">
                <FilePicker id="ground-truth-guide" accept=".jsonl,.ndjson" disabled={!ready} onChange={(e) => void loadFile(e, "guide")}>Load string guides</FilePicker>
                <FilePicker id="ground-truth-touches" accept=".json" disabled={!ready} onChange={(e) => void loadFile(e, "touch")}>Load touch timestamps</FilePicker>
                {guides && <label className="inline-flex items-center gap-2 px-2 text-xs text-muted-foreground">
                  <input type="checkbox" className="accent-primary" checked={showGuides} onChange={(e) => setShowGuides(e.target.checked)} /> Show guides
                </label>}
                <label className="ml-auto inline-flex items-center gap-2 text-xs text-muted-foreground">Source FPS
                  <input type="number" min="1" max="1000" step="0.001" value={fps} disabled={!ready}
                    className={input + " w-24 py-1.5"} onChange={(e) => {
                      const value = e.target.valueAsNumber;
                      if (value >= 1 && value <= 1000) setFps(value);
                    }} onBlur={() => { if (ready && events.length) persist(events); }} />
                </label>
              </div>
              {touches.length > 0 && <div className="flex flex-wrap items-center gap-2 text-sm">
                <label className="flex min-w-0 flex-wrap items-center gap-2 text-muted-foreground">Touch event
                  <select className={input} value={draft.touchEventIndex ?? ""}
                    onChange={(e) => e.target.value === ""
                      ? setDraft((current) => ({ ...current, touchEventIndex: null }))
                      : goToTouch(Number(e.target.value))}>
                    <option value="">Manual label</option>
                    {touches.map((item) => <option key={item.index} value={item.index}>
                      #{item.index} · {seconds(item.time)}{events.some((row) => row.touchEventIndex === item.index) ? " · labeled" : ""}
                    </option>)}
                  </select>
                </label>
                <button type="button" className={button} disabled={draft.touchEventIndex === null || draft.touchEventIndex <= 0}
                  onClick={() => goToTouch(draft.touchEventIndex - 1)}>Previous touch</button>
                <button type="button" className={button} disabled={draft.touchEventIndex === touches.length - 1}
                  onClick={() => goToTouch(draft.touchEventIndex === null ? 0 : draft.touchEventIndex + 1)}>Next touch</button>
              </div>}
            </div>}
            <div className="flex flex-wrap items-center justify-center gap-x-5 gap-y-2 border-t border-primary/10 bg-white/25 p-4 text-xs text-muted-foreground">
              <span><kbd className={keycap}>Space</kbd> Play or pause</span>
              <span><kbd className={keycap}>←</kbd> <kbd className={keycap}>→</kbd> Step a frame</span>
              <span><kbd className={keycap}>I</kbd> Mark start</span>
              <span><kbd className={keycap}>O</kbd> Mark end</span>
            </div>
          </section>

          <section data-reveal="entry" className={card + " space-y-4 p-4 sm:p-5"}>
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-lg font-semibold tracking-tight">{editing ? "Edit annotation" : "New annotation"}</h2>
              <button type="button" className={button} onClick={resetDraft}>{editing ? "Cancel" : "Clear"}</button>
            </div>
            <label className="block text-sm font-medium">Event type
              <select className={input + " mt-1.5 block w-full font-normal"} value={draft.type} onChange={(e) => setDraft({ ...draft, type: e.target.value as EventType })}>
                {Object.entries(EVENT_TYPES).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
              </select>
            </label>
            <fieldset>
              <legend className="mb-2 text-sm font-medium">String {draft.stringId === null ? "" : "· " + stringName(draft.stringId)}</legend>
              <div className="grid grid-cols-4 gap-1.5 min-[390px]:grid-cols-8">
                {STRING_IDS.map((id) => <button type="button" key={id} aria-label={"String " + id} aria-pressed={draft.stringId === id}
                  className={"rounded-xl border py-2 text-center text-sm font-medium tabular-nums transition-colors " + (draft.stringId === id
                    ? "border-primary bg-primary text-primary-foreground shadow-sm"
                    : "border-primary/15 bg-white/50 hover:border-primary/30 hover:bg-white")}
                  onClick={() => setDraft({ ...draft, stringId: draft.stringId === id ? null : id })}>{stringName(id)}</button>)}
              </div>
            </fieldset>
            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1.5">
                <p className="text-xs font-medium">Release or start</p>
                <button type="button" className={button + " w-full"} disabled={!ready} onClick={() => mark("startSec")}>Mark start</button>
                <p className="text-xs tabular-nums text-muted-foreground">{draft.startSec === null ? "Unset" : seconds(draft.startSec)}</p>
              </div>
              <div className="space-y-1.5">
                <p className="text-xs font-medium">Visible end (optional)</p>
                <button type="button" className={button + " w-full"} disabled={!ready} onClick={() => mark("endSec")}>Mark end</button>
                {draft.endSec === null ? <p className="text-xs text-muted-foreground">Unknown</p> :
                  <button type="button" onClick={() => setDraft({ ...draft, endSec: null })}
                    className="block text-xs tabular-nums text-primary underline underline-offset-2" title="Clear end">{seconds(draft.endSec)} · clear</button>}
              </div>
            </div>
            {draft.touchEventIndex !== null && <p className="flex items-center justify-between text-xs text-muted-foreground">
              Touch #{draft.touchEventIndex}
              <button type="button" className="text-primary underline underline-offset-2" onClick={() => setDraft({ ...draft, touchEventIndex: null })}>Detach</button>
            </p>}
            <label className="block text-sm font-medium">Notes (optional)
              <textarea className={input + " mt-1.5 block min-h-[68px] w-full resize-y font-normal"} maxLength={1000} value={draft.notes}
                onChange={(e) => setDraft({ ...draft, notes: e.target.value })} />
            </label>
            <button type="button" className={primary + " w-full"} disabled={!ready} onClick={save}>Save annotation</button>
          </section>
        </div>

        <section data-reveal="entry" className={card + " overflow-hidden"}>
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-primary/10 p-4 sm:px-5">
            <h2 className="text-lg font-semibold tracking-tight">Saved annotations <span className="ml-1 rounded-full bg-primary/10 px-2.5 py-1 text-sm font-medium tabular-nums">{events.length}</span></h2>
            {file && <div className="flex flex-wrap gap-2">
              <FilePicker id="ground-truth-import" accept=".json" disabled={!ready} onChange={(e) => void loadFile(e, "labels")}>Import JSON</FilePicker>
              <button type="button" className={button} disabled={!ready || !events.length} onClick={() => download(
                baseName + "_ground_truth.json", JSON.stringify(snapshot(events), null, 2) + "\n", "application/json",
              )}>Export JSON</button>
              <button type="button" className={button} disabled={!events.length} onClick={() => download(
                baseName + "_timeline.csv", timelineCsv(events), "text/csv",
              )}>Export timeline CSV</button>
              <button type="button" className={button} disabled={!benchmarkRows} title="Exports linked plucks and no-pluck labels for the touch benchmark"
                onClick={() => download(baseName + "_touch_labels.csv", touchCsv(events), "text/csv")}>Export touch labels ({benchmarkRows})</button>
            </div>}
          </div>
          {events.length === 0 ? <p className="p-4 text-sm text-muted-foreground sm:p-5">Saved labels appear here. The original video stays on your computer.</p> :
            <div className="overflow-x-auto">
              <table className="w-full text-left text-sm">
                <thead className="bg-white/40 text-xs text-muted-foreground">
                  <tr>{["Start", "Visible end", "String", "Event", "Touch", "Notes", "Actions"].map((col) =>
                    <th key={col} scope="col" className="px-4 py-3 font-medium">{col}</th>)}</tr>
                </thead>
                <tbody>
                  {events.map((row) => <tr key={row.id} className="border-t border-primary/10 hover:bg-white/50">
                    <td className="whitespace-nowrap px-4 py-2.5 font-mono"><button type="button" onClick={() => seek(row.startSec)} className="text-primary underline underline-offset-2">{seconds(row.startSec)}</button></td>
                    <td className="whitespace-nowrap px-4 py-2.5 font-mono">{row.endSec === null ? "—" : seconds(row.endSec)}</td>
                    <td className="px-4 py-2.5">{row.stringId === null ? "—" : stringName(row.stringId)}</td>
                    <td className="px-4 py-2.5">{EVENT_TYPES[row.type]}</td>
                    <td className="px-4 py-2.5">{row.touchEventIndex === null ? "—" : "#" + row.touchEventIndex}</td>
                    <td className="max-w-xs whitespace-pre-wrap break-words px-4 py-2.5 text-muted-foreground">{row.notes || "—"}</td>
                    <td className="whitespace-nowrap px-4 py-2.5">
                      {removeId === row.id ? <span className="inline-flex gap-2">
                        <button type="button" className="text-red-800 underline underline-offset-2" onClick={() => {
                          if (editing === row.id) resetDraft();
                          persist(events.filter((item) => item.id !== row.id));
                          setRemoveId(null);
                          setStatus("Annotation deleted.");
                        }}>Confirm delete</button>
                        <button type="button" className="text-muted-foreground underline underline-offset-2" onClick={() => setRemoveId(null)}>Cancel</button>
                      </span> : <span className="inline-flex gap-3">
                        <button type="button" className="text-primary underline underline-offset-2" onClick={() => edit(row)}>Edit</button>
                        <button type="button" className="text-muted-foreground underline underline-offset-2 hover:text-red-800" onClick={() => setRemoveId(row.id)}>Delete</button>
                      </span>}
                    </td>
                  </tr>)}
                </tbody>
              </table>
            </div>}
        </section>
      </main>
    </div>
  );
}
