import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { Maximize2, Pause, Play } from 'lucide-react';
import { Dialog, DialogContent, DialogTitle, DialogTrigger } from '@/components/ui/dialog';
import { pitchEvents, sampleVideo as recording } from '@/lib/performanceSample';
import './performance-preview.css';

// RMS of 50 consecutive 200 ms windows of this recording, normalized to 3–20 px.
const waveform = [
  4, 4, 4, 16, 14, 9, 5, 4, 4, 4, 3, 14, 10, 20, 12, 11, 13, 8, 6, 5, 5, 4, 4, 11, 7,
  9, 8, 6, 5, 13, 8, 6, 9, 11, 9, 8, 7, 8, 7, 6, 6, 6, 5, 4, 4, 4, 3, 3, 3, 3,
];

export default function PerformancePreview({ onPluck }: { onPluck: (stringId: number) => void }) {
  const playerBar = useRef<HTMLDivElement>(null);
  const [origin, setOrigin] = useState<CSSProperties>();
  const audio = useRef<HTMLAudioElement>(null);
  const video = useRef<HTMLVideoElement>(null);
  const [playing, setPlaying] = useState(false);
  const [time, setTime] = useState(0);
  const [duration, setDuration] = useState(10);
  const [error, setError] = useState(false);

  useEffect(() => {
    const player = audio.current;
    if (!playing || !player || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    let frame: number;
    let last = player.currentTime - .05;
    const follow = () => {
      const now = player.currentTime;
      // Don't replay every skipped note while seeking.
      if (!player.seeking && now - last < .18) {
        for (const event of pitchEvents) {
          if (event.time > last && event.time <= now) onPluck(event.stringId);
        }
      }
      last = now;
      frame = requestAnimationFrame(follow);
    };
    follow();
    return () => cancelAnimationFrame(frame);
  }, [playing, onPluck]);

  useEffect(() => {
    const player = audio.current;
    return () => {
      if (player && !player.paused) player.pause();
    };
  }, []);

  function seek(seconds: number) {
    if (audio.current) audio.current.currentTime = seconds;
    setTime(seconds);
  }

  async function toggleAudio() {
    const player = audio.current;
    if (!player) return;
    if (!player.paused) {
      player.pause();
      return;
    }
    setError(false);
    try {
      await player.play();
    } catch (reason) {
      if (!(reason instanceof DOMException && reason.name === 'AbortError')) setError(true);
    }
  }

  function switchMode(open: boolean) {
    if (open) {
      const bounds = playerBar.current?.getBoundingClientRect();
      if (bounds) {
        setOrigin({
          '--player-x': `${bounds.left + bounds.width / 2 - window.innerWidth / 2}px`,
          '--player-y': `${bounds.top + bounds.height / 2 - window.innerHeight / 2}px`,
        } as CSSProperties);
      }
      if (audio.current && !audio.current.paused) audio.current.pause();
    } else if (video.current) {
      if (!video.current.paused) video.current.pause();
      if (video.current.readyState > 0) seek(video.current.ended ? 0 : video.current.currentTime);
    }
  }

  return (
    <div className="saung-player" ref={playerBar}>
      <audio
        ref={audio}
        preload="none"
        src={recording}
        onLoadedMetadata={event => setDuration(event.currentTarget.duration)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onTimeUpdate={event => setTime(event.currentTarget.currentTime)}
        onEnded={() => { setPlaying(false); seek(0); }}
      />
      <button
        type="button"
        className="saung-play"
        data-playing={playing || undefined}
        aria-label={playing ? 'Pause saung-gauk audio' : 'Play saung-gauk audio'}
        onClick={toggleAudio}
      >
        <span className="sound-echo" aria-hidden="true" />
        {playing
          ? <Pause size={18} fill="currentColor" aria-hidden="true" />
          : <Play size={18} fill="currentColor" className="ml-0.5" aria-hidden="true" />}
      </button>
      <div className="min-w-0 flex-1">
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-sm font-semibold">Saung-gauk</span>
          <span className="text-xs font-medium tabular-nums text-white/85">
            0:{String(Math.max(0, Math.ceil(Math.round(duration) - time))).padStart(2, '0')}
          </span>
        </div>
        {error ? (
          <p role="alert" className="text-xs leading-6">Audio unavailable</p>
        ) : (
          <div className="saung-wave">
            <div className="flex h-full items-center justify-between" aria-hidden="true">
              {waveform.map((height, index) => (
                <span
                  className={index / waveform.length < time / duration ? 'bg-[#ffda9e]' : 'bg-white/75'}
                  style={{ height }}
                  key={index}
                />
              ))}
            </div>
            {time > 0 && (
              <span className="absolute top-0 h-full bg-white shadow-sm" style={{ left: `${100 * time / duration}%` }} />
            )}
            <input
              type="range"
              min={0}
              max={duration}
              step={0.05}
              value={time}
              onChange={event => seek(event.currentTarget.valueAsNumber)}
              aria-label="Seek through the performance"
              aria-valuetext={`${time.toFixed(1)} of ${Math.round(duration)} seconds`}
            />
          </div>
        )}
      </div>
      <Dialog onOpenChange={switchMode}>
        <DialogTrigger className="saung-expand" aria-label="Watch a 10-second saung-gauk performance" title="Watch video">
          <Maximize2 size={18} aria-hidden="true" />
        </DialogTrigger>
        <DialogContent aria-describedby={undefined} style={origin} className="saung-preview glass-strong w-[94%] max-w-4xl gap-3 rounded-[1.75rem] p-3 sm:rounded-[1.75rem] [&>button]:right-3 [&>button]:top-2.5 [&>button]:grid [&>button]:size-9 [&>button]:place-items-center [&>button]:rounded-full [&>button]:bg-white/60 [&>button]:shadow-sm">
          <DialogTitle className="pl-2 pr-10 pt-2 text-base">Saung-gauk performance</DialogTitle>
          <video
            ref={video}
            className="max-h-[75svh] w-full rounded-[1.125rem] bg-black"
            src={recording}
            aria-label="A musician playing the Burmese harp"
            onLoadedMetadata={event => { event.currentTarget.currentTime = time; }}
            autoPlay
            controls
            playsInline
          />
        </DialogContent>
      </Dialog>
    </div>
  );
}
