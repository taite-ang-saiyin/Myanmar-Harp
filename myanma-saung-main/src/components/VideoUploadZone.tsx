import { useState } from 'react';
import { CloudUpload, FileVideo } from 'lucide-react';
import './analyzer-feedback.css';

interface VideoUploadZoneProps {
  onUpload: (file: File) => void;
  onError: (message: string) => void;
}

const VideoUploadZone = ({ onUpload, onError }: VideoUploadZoneProps) => {
  const [isDragOver, setIsDragOver] = useState(false);

  const handleFile = (file?: File) => {
    if (!file) return;
    if (!file.type.startsWith('video/')) {
      onError('Choose a video file, such as an MP4, MOV or WebM recording.');
      return;
    }
    onUpload(file);
  };

  const Icon = isDragOver ? FileVideo : CloudUpload;

  return (
    <label
      onDrop={(event) => {
        event.preventDefault();
        setIsDragOver(false);
        handleFile(event.dataTransfer.files[0]);
      }}
      onDragOver={(event) => {
        event.preventDefault();
        setIsDragOver(true);
      }}
      onDragLeave={(event) => {
        if (event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget)) return;
        setIsDragOver(false);
      }}
      data-drag={isDragOver}
      className={`group analyzer-enter video-drop flex min-h-[19rem] cursor-pointer flex-col items-center justify-center rounded-[1.5rem] border border-dashed px-4 py-10 text-center transition-colors focus-within:ring-2 focus-within:ring-ring sm:min-h-[22rem] ${
        isDragOver ? 'border-primary bg-accent/60' : 'border-primary/35 bg-white/30 hover:border-primary/60 hover:bg-white/50'
      }`}
    >
      <input
        type="file"
        accept="video/*"
        aria-label="Choose video"
        aria-describedby="video-upload-hint"
        onChange={(event) => {
          handleFile(event.target.files?.[0]);
          event.target.value = '';
        }}
        className="sr-only"
      />
      <span className="glass-strong video-drop-icon mb-6 grid size-[4.5rem] place-items-center rounded-full text-[color:var(--brass)]">
        <Icon className="size-8" strokeWidth={1.5} aria-hidden="true" />
      </span>
      <span key={String(isDragOver)} className="analyzer-enter text-xl font-semibold tracking-tight">
        {isDragOver ? 'Release to analyze' : 'Drop your video here'}
      </span>
      <span className="mt-2 text-sm text-muted-foreground">MP4, MOV or WebM</span>
      <span className="button-primary mt-6 group-hover:bg-[color:var(--brass)]">Choose video</span>
      <span id="video-upload-hint" className="mt-4 text-xs text-muted-foreground">
        Analysis starts automatically.
      </span>
    </label>
  );
};

export default VideoUploadZone;
