import { Check, Circle, CircleDot } from 'lucide-react';
import './analyzer-feedback.css';

interface SoundWaveLoaderProps {
  status: 'uploading' | 'queued' | 'analyzing';
  fileName: string | null;
  stage?: string;
  framesProcessed?: number;
  framesTotal?: number;
}

const statusMessages = {
  uploading: 'Uploading video…',
  queued: 'Waiting for analysis…',
  analyzing: 'Analyzing performance…',
};

const steps = [
  { id: 'preparing_clip', label: 'Prepare', message: 'Preparing your recording…' },
  { id: 'running_prediction', label: 'Track', message: 'Tracking hands and strings…' },
  { id: 'checking_strikes', label: 'Vibration', message: 'Checking string vibrations…' },
  { id: 'analyzing_audio', label: 'Audio', message: 'Matching plucks to the audio…' },
];

const SoundWaveLoader = ({ status, fileName, stage, framesProcessed, framesTotal }: SoundWaveLoaderProps) => {
  const current = steps.findIndex(step => step.id === stage);
  const message = steps[current]?.message ?? statusMessages[status];
  const tracking = stage === 'running_prediction' && framesProcessed != null && framesTotal != null && framesTotal > 0;
  return (
    <div className="glass analyzer-enter flex min-h-[22rem] min-w-0 flex-col items-center justify-center rounded-3xl px-3 py-7 text-center sm:px-5">
      <div aria-hidden="true" className="analysis-wave mb-5 flex h-12 items-center gap-1.5">
        {[9, 17, 30, 20, 38, 48, 33, 20, 30, 17, 9].map((height, index) => (
          <span
            key={index}
            className="w-1.5 rounded-full"
            style={{ height, animationDelay: `${index * -105}ms` }}
          />
        ))}
      </div>
      <div role="status" className="max-w-full">
        <p key={message} className="analyzer-enter text-balance font-display text-2xl font-medium tracking-tight sm:text-3xl">{message}</p>
        <p className="mt-2 truncate text-sm text-muted-foreground">{fileName}</p>
      </div>
      <ol aria-label="Analysis stages" className="mt-6 grid w-full max-w-sm grid-cols-4">
        {steps.map(({ id, label }, index) => {
          const Icon = current > index ? Check : current === index ? CircleDot : Circle;
          return (
            <li key={id} aria-current={current === index ? 'step' : undefined}
              className="analysis-stage relative grid justify-items-center gap-1 text-[11px] font-medium text-muted-foreground sm:text-xs">
              <span className={`grid size-6 place-items-center rounded-full border border-white/80 shadow-sm transition-colors ${current >= index ? 'bg-primary text-primary-foreground' : 'bg-white/60'}`}>
                <Icon className="analyzer-enter" size={14} aria-hidden="true" />
              </span>
              {label}
              {current > index && <span className="sr-only"> complete</span>}
            </li>
          );
        })}
      </ol>
      <div className="mt-4 flex min-h-11 w-full max-w-sm flex-col justify-center">
        {tracking && (
          <>
            <progress aria-label="Frames processed" className="sr-only" value={framesProcessed} max={framesTotal} />
            <div aria-hidden="true" className="h-1.5 overflow-hidden rounded-full bg-primary/10 shadow-inner">
              <div className="h-full origin-left rounded-full bg-gradient-to-r from-primary to-[var(--brass)] motion-safe:transition-transform motion-safe:duration-500"
                style={{ transform: `scaleX(${Math.min(1, framesProcessed / framesTotal)})` }} />
            </div>
            <p className="mt-2 text-xs tabular-nums text-muted-foreground">
              {framesProcessed.toLocaleString()} of {framesTotal.toLocaleString()} frames
            </p>
          </>
        )}
      </div>
      <p className="text-balance text-sm text-muted-foreground">
        {status === 'uploading' ? 'Keep this page open until the upload finishes.' : 'You can return to this page to check your results.'}
      </p>
    </div>
  );
};

export default SoundWaveLoader;
