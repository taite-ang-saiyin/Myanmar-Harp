import { useId, useState } from 'react';
import { AudioLines, Check, Film, ShieldCheck } from 'lucide-react';
import GlassLens from './GlassLens';
import './analyzer-feedback.css';

export type DatasetVideo = {
  id: string;
  name: string;
  bytes: number;
  duration: number;
};

interface DatasetPickerProps {
  videos: DatasetVideo[];
  apiBase: string;
  onAnalyze: (video: DatasetVideo, start: number, seconds: number | null) => void;
}

const TEST_SECONDS = 5;

function timestamp(seconds: number) {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
}

function fileSize(bytes: number) {
  return bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
}

const DatasetPicker = ({ videos, apiBase, onAnalyze }: DatasetPickerProps) => {
  const group = useId();
  const [selectedId, setSelectedId] = useState<string>();
  const [full, setFull] = useState(false);
  const [start, setStart] = useState(0);

  if (!videos.length) {
    return <p className="py-6 text-center text-sm text-muted-foreground">No videos found in Dataset.</p>;
  }

  const selected = videos.find(video => video.id === selectedId)
    ?? videos.reduce((a, b) => a.duration <= b.duration ? a : b);
  const maxStart = Math.max(0, Math.floor(selected.duration - TEST_SECONDS));
  const clipStart = full ? 0 : Math.min(start, maxStart);
  const seconds = full ? null : Math.min(TEST_SECONDS, selected.duration);

  return (
    <div className="analyzer-enter grid items-stretch gap-5 lg:grid-cols-[1.65fr_minmax(19rem,1fr)] lg:gap-6">
      <fieldset className="min-w-0 self-center">
        <legend className="sr-only">Choose a dataset video</legend>
        <div className="grid grid-cols-2 gap-2.5 min-[500px]:grid-cols-3 sm:gap-3">
          {videos.map(video => {
            const checked = video.id === selected.id;
            return (
              <label key={video.id} className="relative min-w-0 cursor-pointer">
                <input
                  type="radio"
                  name={group + '-recording'}
                  className="peer sr-only"
                  checked={checked}
                  onChange={() => {
                    setSelectedId(video.id);
                    setStart(0);
                  }}
                />
                <span className="recording-choice block overflow-hidden rounded-2xl peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ring">
                  <span className="relative grid aspect-video place-items-center overflow-hidden bg-secondary">
                    <Film aria-hidden="true" className="size-5 text-muted-foreground" />
                    <img
                      src={`${apiBase}/api/dataset/${encodeURIComponent(video.id)}/thumbnail`}
                      width={320}
                      height={180}
                      className="absolute inset-0 size-full object-cover"
                      alt=""
                      onError={event => { event.currentTarget.hidden = true; }}
                    />
                    {checked && (
                      <span className="recording-check absolute left-2 top-2 grid size-6 place-items-center rounded-full border border-white/90 bg-white/90 text-primary shadow-sm">
                        <Check size={15} strokeWidth={3} aria-hidden="true" />
                      </span>
                    )}
                    <span className="absolute bottom-1.5 right-1.5 rounded-md bg-black/65 px-1.5 py-0.5 text-[11px] font-medium tabular-nums text-white">
                      {timestamp(video.duration)}
                    </span>
                  </span>
                  <span title={video.name} className="block truncate px-2 py-1.5 text-xs font-semibold sm:px-3 sm:text-[13px]">
                    {video.name}
                  </span>
                </span>
              </label>
            );
          })}
        </div>
      </fieldset>

      <div className="glass flex min-w-0 flex-col justify-between gap-3 rounded-3xl p-4 sm:px-5">
        <div className="flex min-w-0 items-baseline justify-between gap-3">
          <h2 className="font-display text-2xl font-medium tracking-tight">Clip settings</h2>
          <span key={selected.id} className="analyzer-enter text-xs font-medium text-muted-foreground">{fileSize(selected.bytes)}</span>
        </div>
        <fieldset className="min-w-0">
          <legend className="sr-only">Analysis range</legend>
          <div className="clip-switch relative isolate grid grid-cols-2 rounded-full p-1">
            <GlassLens active={full ? 1 : 0} count={2} />
            {[false, true].map(whole => (
              <label key={String(whole)} className="relative cursor-pointer">
                <input
                  type="radio"
                  className="peer sr-only"
                  name={group + '-range'}
                  checked={full === whole}
                  onChange={() => setFull(whole)}
                />
                <span className="grid min-h-9 place-items-center rounded-full px-1 text-center text-xs font-medium transition-colors peer-checked:font-semibold peer-focus-visible:outline peer-focus-visible:outline-2 peer-focus-visible:outline-ring sm:text-sm">
                  {whole ? 'Full recording' : `${TEST_SECONDS}-second test`}
                </span>
              </label>
            ))}
          </div>
        </fieldset>

        {full ? (
          <p className="analyzer-enter flex min-h-11 items-center justify-between gap-2 text-sm">
            Recording length <span className="font-semibold tabular-nums">{timestamp(selected.duration)}</span>
          </p>
        ) : (
          <label className="analyzer-enter block text-sm">
            <span className="flex items-center justify-between">
              Start time
              <span aria-hidden="true" className="font-semibold tabular-nums">
                {timestamp(clipStart)} – {timestamp(clipStart + seconds)}
              </span>
            </span>
            <input
              type="range"
              min={0}
              max={maxStart}
              value={clipStart}
              disabled={maxStart === 0}
              aria-valuetext={`From ${clipStart} to ${clipStart + seconds} seconds`}
              onChange={event => setStart(event.target.valueAsNumber)}
              className="block h-6 w-full cursor-pointer accent-primary disabled:cursor-default"
            />
          </label>
        )}
        <p className="flex items-start gap-2 text-xs leading-4 text-muted-foreground">
          <ShieldCheck className="size-4 shrink-0" aria-hidden="true" />
          Analysis uses a copy at up to 720p and 60 fps. Your original stays untouched.
        </p>
        <button
          type="button"
          className="button-primary w-full"
          onClick={() => onAnalyze(selected, clipStart, seconds)}
        >
          <AudioLines size={17} aria-hidden="true" /> Analyze video
        </button>
      </div>
    </div>
  );
};

export default DatasetPicker;
