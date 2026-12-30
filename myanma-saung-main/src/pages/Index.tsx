import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import WorkspaceBackground from '@/components/WorkspaceBackground';
import SiteNav from '@/components/SiteNav';
import GlassLens from '@/components/GlassLens';
import DatasetPicker, { type DatasetVideo } from '@/components/DatasetPicker';
import VideoUploadZone from '@/components/VideoUploadZone';
import SoundWaveLoader from '@/components/SoundWaveLoader';
import MusicalNotesDisplay from '@/components/MusicalNotesDisplay';
import PerformanceTimeline, { type TimelineEventPayload } from '@/components/PerformanceTimeline';
import { formatSeconds } from '@/lib/formatSeconds';
import { ArrowUpRight, AudioLines, ChevronDown, CircleAlert, Download, FolderOpen, Hand, RefreshCw, ScanLine, Upload } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

type ProcessingStatus = 'idle' | 'uploading' | 'queued' | 'analyzing' | 'complete';
type DatasetResponse = { videos: DatasetVideo[]; model_ready: boolean };
type DatasetClip = { video: DatasetVideo; start: number; seconds: number | null };

interface PredictionResponse {
  predicted_video_url?: string | null;
  ksy_notes?: string[];
  frames_processed?: number;
  hand_backend?: 'spark' | 'local' | 'hybrid' | 'disabled';
  hand_inference_sec?: number | null;
  final_codec?: string;
  input_has_audio_track?: boolean;
  has_audio_track?: boolean;
  touch_events?: TouchMappingPayload[];
  strike_results?: StrikeResultPayload[];
  right_decision_events_json_path?: string | null;
  right_strike_events_json_path?: string | null;
  right_audio_decision_events_json_path?: string | null;
  right_audio_strike_events_json_path?: string | null;
  right_av_decision_events_json_path?: string | null;
  right_av_strike_events_json_path?: string | null;
  right_audio_decision_events?: AudioDecisionEventPayload[];
  right_audio_strike_events?: Record<string, unknown>[];
  right_av_decision_events?: Record<string, unknown>[];
  right_av_strike_events?: AvStrikeEventPayload[];
  right_av_alternating_on_off_slots_json_path?: string | null;
  right_av_alternating_on_off_slots?: AlternatingOnOffSlotsPayload | null;
  right_audio_decision_events_count?: number;
  right_audio_strike_events_count?: number;
  right_av_decision_events_count?: number;
  right_av_strike_events_count?: number;
  av_inference?: {
    error?: string;
    audio_error?: string;
    audio_enabled?: boolean;
    fusion_mode?: string;
    audio_decision_mode?: string;
    audio_attack_timeline?: boolean;
    tuning_calibrated?: boolean;
    right_audio_decision_events_count?: number;
    right_audio_strike_events_count?: number;
    right_av_decision_events_count?: number;
    right_av_strike_events_count?: number;
  } | null;
  analysis_debug_report_path?: string | null;
  analysis_debug_report_url?: string | null;
  analysis_debug_snapshot_count?: number;
  analysis_debug_summary?: {
    flag_counts?: Record<string, number>;
    audio_status_counts?: Record<string, number>;
    fusion_status_counts?: Record<string, number>;
  } | null;
  run_profile?: {
    profile?: string;
    audio_decision_mode?: string | null;
  } | null;
}

interface PredictionJobResponse {
  job_id?: string;
  status?: 'queued' | 'processing' | 'complete' | 'failed' | string;
  stage?: string;
  frames_processed?: number;
  frames_total?: number;
  file_name?: string;
  result?: PredictionResponse | null;
  error?: string | null;
}

interface StrikeMetricsPayload {
  candidate_score?: number;
  peak?: number;
  duration?: number;
  impulse?: number;
  vibrates?: boolean;
}

interface StrikeDecisionDebugPayload {
  decision_reason?: string;
}

interface StrikeResultPayload {
  event_time?: number;
  finger_type?: string;
  touched_id?: number;
  struck_id?: number | null;
  label?: string;
  best_metrics?: StrikeMetricsPayload;
  decision_debug?: StrikeDecisionDebugPayload;
}

interface TouchMappingPayload {
  time_sec?: number;
  timestamp_sec?: number;
  frame_index?: number;
  hand_side?: string;
  hand?: string;
  finger_type?: string;
  touched_string_id?: number;
  string_id?: number;
  touch_conf?: number;
  distance_px?: number;
  contact_x?: number;
  contact_y?: number;
}

interface AudioDecisionTouchPayload {
  timestamp_sec?: number | null;
  frame_index?: number | null;
  hand_side?: string;
  finger_type?: string;
  touched_string_id?: number | null;
  touch_conf?: number | null;
  contact_x?: number | null;
  contact_y?: number | null;
  finger_x?: number | null;
  finger_y?: number | null;
  distance_px?: number | null;
  cv_vibrated_string_id?: number | null;
}

interface AudioDecisionAudioPayload {
  status?: string;
  touch_time_sec?: number | null;
  onset_time_sec?: number | null;
  onset_score?: number | null;
  pitch_backend?: string | null;
  f0_hz?: number | null;
  pitch_conf?: number | null;
  matched_string_id?: number | null;
  estimated_string_id?: number | null;
  string_estimate?: { evidence?: string[] };
  cents_error?: number | null;
  note_name?: string | null;
  target_frequency_hz?: number | null;
  recognition_source?: string | null;
}

interface AudioDecisionDecisionPayload {
  struck_string_id?: number | null;
  confidence?: number;
  confidence_label?: string;
  reject_reason?: string | null;
}

interface AudioDecisionEventPayload {
  event_id?: string;
  touch?: AudioDecisionTouchPayload;
  audio?: AudioDecisionAudioPayload;
  decision?: AudioDecisionDecisionPayload;
}

interface AvStrikeEventPayload {
  event_id?: string;
  timestamp_sec?: number;
  frame_index?: number | null;
  finger_type?: string;
  touched_string_id?: number | null;
  struck_string_id?: number | null;
  peak_frame?: number | null;
  confidence?: number;
  confidence_label?: string;
  strategy?: string;
  note_name?: string | null;
  f0_hz?: number | null;
  target_frequency_hz?: number | null;
  pitch_conf?: number | null;
  cents_error?: number | null;
  recognition_source?: string | null;
}


interface AlternatingSlotStringCandidatePayload {
  string_id?: number;
  count?: number;
  confidence_sum?: number;
  max_confidence?: number;
}

interface AlternatingSlotEntryPayload {
  beat_index?: number;
  beat_time_sec?: number;
  strings?: number[];
  left_hand_involved?: boolean;
  left_hand_note?: string;
  left_hand_touch_count_near_slot?: number;
  string_candidates?: AlternatingSlotStringCandidatePayload[];
}

interface AlternatingOnOffSlotsPayload {
  format?: string;
  slot_start?: 'on_beat' | 'off_beat' | string;
  sequence_length?: number;
  sequence?: Array<Record<string, AlternatingSlotEntryPayload>>;
}

interface PredictionDebugSummary {
  predictedVideoUrlRaw: string | null;
  framesProcessed: number | null;
  handBackend: PredictionResponse['hand_backend'];
  handInferenceSec: number | null;
  strikeResultsCount: number;
  rightDecisionEventsJsonPath: string | null;
  rightStrikeEventsJsonPath: string | null;
  rightAudioDecisionEventsJsonPath: string | null;
  rightAudioStrikeEventsJsonPath: string | null;
  rightAvDecisionEventsJsonPath: string | null;
  rightAvStrikeEventsJsonPath: string | null;
  rightAudioDecisionEventsCount: number;
  rightAudioStrikeEventsCount: number;
  rightAvDecisionEventsCount: number;
  rightAvStrikeEventsCount: number;
  audioPostprocessError: string | null;
  audioExtractionError: string | null;
  fusionMode: string | null;
  audioDecisionMode: string | null;
  audioAttackTimeline: boolean;
  tuningCalibrated: boolean;
  analysisDebugReportUrl: string | null;
  analysisDebugSnapshotCount: number;
  analysisDebugFlagCounts: Record<string, number>;
  responseKeys: string[];
}

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

const EVENT_ACTIVE_WINDOW_SEC = 0.2;
const DISPLAY_FINGER_TYPES = new Set(['thumb', 'index']);
const MAX_AUDIO_F0_HZ = 1000;
const ACCURATE_MODE_MAX_STRIKE_EVENTS = 500;
const ACTIVE_PREDICTION_JOB_STORAGE_KEY = 'myanmar-harp-active-prediction-job';

const analyzerSteps = [
  { icon: ScanLine, title: 'String detection', text: 'Locate the strings in each frame.' },
  { icon: Hand, title: 'Hand tracking', text: 'Follow the fingertips as they touch the strings.' },
  { icon: AudioLines, title: 'Pitch matching', text: 'Compare each touch with the recorded sound.' },
];


const Index = () => {
  const [queryParams, setQueryParams] = useSearchParams();
  const [initialJob] = useState(() => {
    const id = queryParams.get('job');
    return id && /^[a-f0-9]{32}$/.test(id) ? id : null;
  });
  const [status, setStatus] = useState<ProcessingStatus>(initialJob ? 'analyzing' : 'idle');
  const [dataset, setDataset] = useState<DatasetResponse | 'unavailable' | null>(null);
  const [source, setSource] = useState<'dataset' | 'upload'>('dataset');
  const sourcePanel = useRef<HTMLElement>(null);
  const previousHeight = useRef(0);
  const [progress, setProgress] = useState<PredictionJobResponse | null>(null);
  const videos = dataset && dataset !== 'unavailable' ? dataset.videos : [];
  const modelMissing = dataset !== 'unavailable' && dataset?.model_ready === false;
  const showDataset = videos.length > 0 && source === 'dataset';
  const [predictedVideoUrl, setPredictedVideoUrl] = useState<string | null>(null);
  const [ksyNotes, setKsyNotes] = useState<string[]>([]);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [videoLoadError, setVideoLoadError] = useState<string | null>(null);
  const [outputCodec, setOutputCodec] = useState<string | null>(null);
  const [inputHasAudioTrack, setInputHasAudioTrack] = useState<boolean | null>(null);
  const [hasAudioTrack, setHasAudioTrack] = useState<boolean | null>(null);
  const [touchEvents, setTouchEvents] = useState<TouchMappingPayload[]>([]);
  const [strikeResults, setStrikeResults] = useState<StrikeResultPayload[]>([]);
  const [audioDecisionEvents, setAudioDecisionEvents] = useState<AudioDecisionEventPayload[]>([]);
  const [avStrikeEvents, setAvStrikeEvents] = useState<AvStrikeEventPayload[]>([]);
  const [alternatingOnOffSlots, setAlternatingOnOffSlots] = useState<AlternatingOnOffSlotsPayload | null>(null);
  const [activeJobId, setActiveJobId] = useState<string | null>(initialJob);
  const [activeJobFileName, setActiveJobFileName] = useState<string | null>(null);
  const [currentVideoTime, setCurrentVideoTime] = useState(0);
  const [videoDurationSec, setVideoDurationSec] = useState(0);
  const [showDetails, setShowDetails] = useState(false);
  const [predictionDebugSummary, setPredictionDebugSummary] = useState<PredictionDebugSummary | null>(null);
  const predictedVideoRef = useRef<HTMLVideoElement | null>(null);

  // Measure only on a source change. An interrupted resize starts at the visible height.
  useLayoutEffect(() => {
    const panel = sourcePanel.current;
    const from = previousHeight.current;
    previousHeight.current = 0;
    if (!from || !panel?.animate || window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
    const to = panel.getBoundingClientRect().height;
    if (Math.abs(to - from) < 1) return;
    const resize = panel.animate(
      [{ height: `${from}px`, overflow: 'clip' }, { height: `${to}px`, overflow: 'clip' }],
      { duration: 380, easing: 'cubic-bezier(.22,.82,.27,1)' },
    );
    return () => resize.cancel();
  }, [source, status]);

  useEffect(() => {
    if (dataset !== null) return;
    const controller = new AbortController();
    const loadDataset = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/dataset`, { signal: controller.signal });
        if (!response.ok) throw new Error();
        const data: DatasetResponse = await response.json();
        if (!Array.isArray(data.videos)) throw new Error();
        setDataset(data);
      } catch {
        if (!controller.signal.aborted) setDataset('unavailable');
      }
    };
    loadDataset();
    return () => controller.abort();
  }, [dataset]);

  const resolveMediaUrl = (relativeOrAbsoluteUrl: string, apiResponseUrl?: string) => {
    if (relativeOrAbsoluteUrl.startsWith('http://') || relativeOrAbsoluteUrl.startsWith('https://')) {
      return relativeOrAbsoluteUrl;
    }

    if (apiResponseUrl) {
      try {
        return new URL(relativeOrAbsoluteUrl, apiResponseUrl).toString();
      } catch {
        // fall through to base URL strategy
      }
    }

    return `${API_BASE_URL}${relativeOrAbsoluteUrl}`;
  };

  const clearActivePredictionJob = () => {
    localStorage.removeItem(ACTIVE_PREDICTION_JOB_STORAGE_KEY);
    setActiveJobId(null);
    setProgress(null);
  };

  const storeActivePredictionJob = (jobId: string, fileName: string | null) => {
    localStorage.setItem(
      ACTIVE_PREDICTION_JOB_STORAGE_KEY,
      JSON.stringify({
        jobId,
        fileName,
        startedAt: Date.now(),
      }),
    );
    setActiveJobId(jobId);
    setActiveJobFileName(fileName);
  };

  const resetPredictionOutput = () => {
    setPredictedVideoUrl(null);
    setKsyNotes([]);
    setErrorMessage(null);
    setVideoLoadError(null);
    setOutputCodec(null);
    setInputHasAudioTrack(null);
    setHasAudioTrack(null);
    setTouchEvents([]);
    setStrikeResults([]);
    setAudioDecisionEvents([]);
    setAvStrikeEvents([]);
    setAlternatingOnOffSlots(null);
    setCurrentVideoTime(0);
    setVideoDurationSec(0);
    setShowDetails(false);
    setPredictionDebugSummary(null);
  };

  const applyPredictionPayload = useCallback((payload: PredictionResponse, apiResponseUrl?: string) => {
    const predictedVideoUrlRaw =
      typeof payload.predicted_video_url === 'string' && payload.predicted_video_url.trim().length > 0
        ? payload.predicted_video_url
        : null;
    setPredictedVideoUrl(
      predictedVideoUrlRaw ? resolveMediaUrl(predictedVideoUrlRaw, apiResponseUrl) : null,
    );
    setKsyNotes(Array.isArray(payload.ksy_notes) ? payload.ksy_notes : []);
    setOutputCodec(payload.final_codec ?? null);
    setInputHasAudioTrack(typeof payload.input_has_audio_track === 'boolean' ? payload.input_has_audio_track : null);
    setHasAudioTrack(typeof payload.has_audio_track === 'boolean' ? payload.has_audio_track : null);
    setTouchEvents(Array.isArray(payload.touch_events) ? payload.touch_events : []);
    setStrikeResults(Array.isArray(payload.strike_results) ? payload.strike_results : []);
    setAudioDecisionEvents(
      Array.isArray(payload.right_audio_decision_events) ? payload.right_audio_decision_events : [],
    );
    setAvStrikeEvents(Array.isArray(payload.right_av_strike_events) ? payload.right_av_strike_events : []);
    setAlternatingOnOffSlots(
      payload.right_av_alternating_on_off_slots && typeof payload.right_av_alternating_on_off_slots === 'object'
        ? payload.right_av_alternating_on_off_slots
        : null,
    );
    setPredictionDebugSummary({
      predictedVideoUrlRaw,
      framesProcessed:
        typeof payload.frames_processed === 'number' && Number.isFinite(payload.frames_processed)
          ? payload.frames_processed
          : null,
      handBackend: payload.hand_backend,
      handInferenceSec:
        typeof payload.hand_inference_sec === 'number' && Number.isFinite(payload.hand_inference_sec)
          ? payload.hand_inference_sec
          : null,
      strikeResultsCount: Array.isArray(payload.strike_results) ? payload.strike_results.length : 0,
      rightDecisionEventsJsonPath:
        typeof payload.right_decision_events_json_path === 'string'
          ? payload.right_decision_events_json_path
          : null,
      rightStrikeEventsJsonPath:
        typeof payload.right_strike_events_json_path === 'string'
          ? payload.right_strike_events_json_path
          : null,
      rightAudioDecisionEventsJsonPath:
        typeof payload.right_audio_decision_events_json_path === 'string'
          ? payload.right_audio_decision_events_json_path
          : null,
      rightAudioStrikeEventsJsonPath:
        typeof payload.right_audio_strike_events_json_path === 'string'
          ? payload.right_audio_strike_events_json_path
          : null,
      rightAvDecisionEventsJsonPath:
        typeof payload.right_av_decision_events_json_path === 'string'
          ? payload.right_av_decision_events_json_path
          : null,
      rightAvStrikeEventsJsonPath:
        typeof payload.right_av_strike_events_json_path === 'string'
          ? payload.right_av_strike_events_json_path
          : null,
      rightAudioDecisionEventsCount:
        Array.isArray(payload.right_audio_decision_events)
          ? payload.right_audio_decision_events.length
          : typeof payload.right_audio_decision_events_count === 'number'
            ? payload.right_audio_decision_events_count
            : 0,
      rightAudioStrikeEventsCount:
        typeof payload.right_audio_strike_events_count === 'number' ? payload.right_audio_strike_events_count : 0,
      rightAvDecisionEventsCount:
        typeof payload.right_av_decision_events_count === 'number' ? payload.right_av_decision_events_count : 0,
      rightAvStrikeEventsCount:
        typeof payload.right_av_strike_events_count === 'number' ? payload.right_av_strike_events_count : 0,
      audioPostprocessError:
        payload.av_inference && typeof payload.av_inference === 'object' && typeof payload.av_inference.error === 'string'
          ? payload.av_inference.error
          : null,
      audioExtractionError:
        payload.av_inference && typeof payload.av_inference === 'object' && typeof payload.av_inference.audio_error === 'string'
          ? payload.av_inference.audio_error
          : null,
      fusionMode:
        payload.av_inference && typeof payload.av_inference === 'object' && typeof payload.av_inference.fusion_mode === 'string'
          ? payload.av_inference.fusion_mode
          : null,
      audioDecisionMode:
        payload.av_inference && typeof payload.av_inference === 'object' && typeof payload.av_inference.audio_decision_mode === 'string'
          ? payload.av_inference.audio_decision_mode
          : payload.run_profile && typeof payload.run_profile === 'object' && typeof payload.run_profile.audio_decision_mode === 'string'
            ? payload.run_profile.audio_decision_mode
            : null,
      audioAttackTimeline: payload.av_inference?.audio_attack_timeline === true,
      tuningCalibrated: payload.av_inference?.tuning_calibrated === true,
      analysisDebugReportUrl:
        typeof payload.analysis_debug_report_url === 'string' && payload.analysis_debug_report_url.length > 0
          ? payload.analysis_debug_report_url
          : null,
      analysisDebugSnapshotCount:
        typeof payload.analysis_debug_snapshot_count === 'number' ? payload.analysis_debug_snapshot_count : 0,
      analysisDebugFlagCounts:
        payload.analysis_debug_summary &&
        typeof payload.analysis_debug_summary === 'object' &&
        payload.analysis_debug_summary.flag_counts &&
        typeof payload.analysis_debug_summary.flag_counts === 'object'
          ? payload.analysis_debug_summary.flag_counts
          : {},
      responseKeys:
        payload && typeof payload === 'object'
          ? Object.keys(payload as Record<string, unknown>).sort()
          : [],
    });
    clearActivePredictionJob();
    setStatus('complete');
  }, []);

  const responseErrorDetail = async (response: Response, fallback: string) => {
    try {
      const errorPayload = await response.json();
      if (typeof errorPayload?.detail === 'string') {
        return errorPayload.detail;
      }
    } catch {
      // Keep fallback message.
    }
    return fallback;
  };

  const handlePredictionJobUpdate = useCallback((job: PredictionJobResponse, apiResponseUrl?: string, sourceName = activeJobFileName) => {
    const jobId = typeof job.job_id === 'string' ? job.job_id : activeJobId;
    const fileName = sourceName ?? job.file_name;
    const jobStatus = String(job.status ?? '').toLowerCase();

    if (jobId && jobStatus !== 'complete' && jobStatus !== 'failed') {
      storeActivePredictionJob(jobId, fileName ?? null);
      setProgress(job);
      setStatus(jobStatus === 'queued' ? 'queued' : 'analyzing');
      return;
    }

    if (jobStatus === 'complete' && job.result && typeof job.result === 'object') {
      setActiveJobFileName(fileName ?? null);
      applyPredictionPayload(job.result, apiResponseUrl);
      return;
    }

    if (jobStatus === 'failed') {
      clearActivePredictionJob();
      setStatus('idle');
      setErrorMessage(job.error || 'Prediction failed.');
    }
  }, [activeJobId, activeJobFileName, applyPredictionPayload]);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(ACTIVE_PREDICTION_JOB_STORAGE_KEY);
      if (!raw) {
        return;
      }
      const parsed = JSON.parse(raw) as { jobId?: string; fileName?: string };
      if (initialJob && parsed.jobId !== initialJob) return;
      if (typeof parsed.jobId !== 'string' || parsed.jobId.length === 0) {
        localStorage.removeItem(ACTIVE_PREDICTION_JOB_STORAGE_KEY);
        return;
      }
      setActiveJobId(parsed.jobId);
      setActiveJobFileName(typeof parsed.fileName === 'string' ? parsed.fileName : null);
      setStatus('analyzing');
    } catch {
      localStorage.removeItem(ACTIVE_PREDICTION_JOB_STORAGE_KEY);
    }
  }, [initialJob]);

  useEffect(() => {
    if (!activeJobId) {
      return;
    }

    let cancelled = false;
    let failures = 0;
    let timer: ReturnType<typeof setTimeout>;
    const pollJob = async () => {
      try {
        const response = await fetch(`${API_BASE_URL}/api/jobs/${encodeURIComponent(activeJobId)}`);
        if (cancelled) return;
        if (response.status === 404) {
          clearActivePredictionJob();
          setQueryParams({}, { replace: true });
          setStatus('idle');
          setErrorMessage('This job is no longer available. Choose the recording again to check for cached results.');
          return;
        }
        if (!response.ok) {
          throw new Error(await responseErrorDetail(response, 'Prediction job could not be found.'));
        }
        const job: PredictionJobResponse = await response.json();
        if (!cancelled) {
          failures = 0;
          setErrorMessage(null);
          handlePredictionJobUpdate(job, response.url);
          if (job.status === 'failed' || job.status === 'complete') return;
        }
      } catch (error) {
        if (cancelled) return;
        failures++;
        if (failures >= 3) {
          setErrorMessage('Waiting for the analysis server to reconnect. Your job link is saved.');
        }
      }
      if (!cancelled) timer = setTimeout(pollJob, 2500);
    };

    pollJob();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [activeJobId, handlePredictionJobUpdate, setQueryParams]);

  const startAnalysis = async (input: File | DatasetClip) => {
    const isClip = 'video' in input;
    const fileName = isClip
      ? input.video.name + (input.seconds === null ? '' : ` · ${input.start}–${input.start + input.seconds} s`)
      : input.name;
    setActiveJobFileName(fileName);
    resetPredictionOutput();
    setStatus(isClip ? 'queued' : 'uploading');

    try {
      const query = new URLSearchParams();
      query.set('audio_enabled', 'true');
      query.set('fusion_mode', 'av_fuse');
      query.set('enable_debug_report', 'true');
      query.set('include_strike_debug', 'true');
      query.set('max_strike_events', String(ACCURATE_MODE_MAX_STRIKE_EVENTS));
      const request: RequestInit = { method: 'POST' };
      if (isClip) {
        query.set('dataset_id', input.video.id);
        query.set('start_sec', String(input.start));
        if (input.seconds !== null) query.set('clip_seconds', String(input.seconds));
      } else {
        request.headers = {
          'Content-Type': input.type || 'application/octet-stream',
          'X-File-Name': input.name,
        };
        request.body = input;
      }
      const response = await fetch(`${API_BASE_URL}/api/jobs/predict-video?${query}`, request);

      if (!response.ok) {
        throw new Error(await responseErrorDetail(response, 'Prediction failed.'));
      }

      const job: PredictionJobResponse = await response.json();
      if (job.job_id) setQueryParams({ job: job.job_id }, { replace: true });
      handlePredictionJobUpdate(job, response.url, fileName);
    } catch (error) {
      clearActivePredictionJob();
      const message = error instanceof Error ? error.message : 'Prediction failed.';
      setErrorMessage(message === 'Failed to fetch'
        ? 'Could not reach the analysis server. Check the connection and choose your video again.'
        : message);
      setStatus('idle');
    }
  };

  const sortedStrikeResults = [...strikeResults].sort(
    (a, b) => (Number(a.event_time) || 0) - (Number(b.event_time) || 0),
  );
  const vibrationEvents = sortedStrikeResults.filter((event) => {
    const label = String(event.label ?? '').toLowerCase();
    return Boolean(event.best_metrics?.vibrates) || label === 'strike';
  });
  const sortedAvStrikeEvents = [...avStrikeEvents].sort(
    (a, b) => (Number(a.timestamp_sec) || 0) - (Number(b.timestamp_sec) || 0),
  );
  const visualReleaseCount = sortedAvStrikeEvents.filter(
    (event) => event.strategy === 'audio_onset_visual_release',
  ).length;
  const useAudioAttackTimeline = predictionDebugSummary?.audioAttackTimeline === true;
  const estimatedAttacks = audioDecisionEvents.filter(
    (event) => event.audio?.status === 'estimated_string' && typeof event.audio.estimated_string_id === 'number'
      && typeof event.audio.onset_time_sec === 'number',
  );
  const unknownAttacks = audioDecisionEvents.filter(
    (event) => (event.audio?.status === 'string_unknown'
      || (event.audio?.status === 'estimated_string' && typeof event.audio.estimated_string_id !== 'number'))
      && typeof event.audio.onset_time_sec === 'number',
  );
  const usingAvStrikeTimeline = useAudioAttackTimeline || sortedAvStrikeEvents.length > 0;
  const timelineEvents: TimelineEventPayload[] =
    usingAvStrikeTimeline
      ? [...sortedAvStrikeEvents.map((event): TimelineEventPayload => ({
          source: 'av',
          event_time: Number(event.timestamp_sec) || 0,
          finger_type: String(event.finger_type ?? '-'),
          touched_id:
            typeof event.touched_string_id === 'number' && Number.isFinite(event.touched_string_id)
              ? event.touched_string_id
              : null,
          struck_id:
            typeof event.struck_string_id === 'number' && Number.isFinite(event.struck_string_id)
              ? event.struck_string_id
              : null,
          label: 'strike',
          peak: null,
          candidate_score: null,
          confidence:
            typeof event.confidence === 'number' && Number.isFinite(event.confidence) ? event.confidence : null,
          confidence_label:
            typeof event.confidence_label === 'string' && event.confidence_label.trim().length > 0
              ? event.confidence_label
              : null,
          strategy:
            typeof event.strategy === 'string' && event.strategy.trim().length > 0 ? event.strategy : null,
        })), ...[...estimatedAttacks, ...unknownAttacks].map((event): TimelineEventPayload => ({
          source: 'av',
          event_time: event.audio!.onset_time_sec!,
          finger_type: String(event.touch?.finger_type || '-'),
          touched_id: event.touch?.touched_string_id ?? null,
          struck_id: event.audio?.estimated_string_id ?? null,
          label: event.audio?.estimated_string_id != null ? 'estimated_string' : 'string_unknown',
          peak: null,
          candidate_score: null,
          confidence: null,
          confidence_label: null,
          strategy: event.audio?.string_estimate?.evidence?.join(', ') ?? null,
        }))].sort((a, b) => a.event_time - b.event_time)
      : vibrationEvents.map((event) => ({
          source: 'vibration',
          event_time: Number(event.event_time) || 0,
          finger_type: String(event.finger_type ?? '-'),
          touched_id:
            typeof event.touched_id === 'number' && Number.isFinite(event.touched_id) ? event.touched_id : null,
          struck_id:
            typeof event.struck_id === 'number' && Number.isFinite(event.struck_id) ? event.struck_id : null,
          label: String(event.label ?? 'unknown'),
          peak:
            typeof event.best_metrics?.peak === 'number' && Number.isFinite(event.best_metrics.peak)
              ? event.best_metrics.peak
              : null,
          candidate_score:
            typeof event.best_metrics?.candidate_score === 'number' &&
            Number.isFinite(event.best_metrics.candidate_score)
              ? event.best_metrics.candidate_score
              : null,
          confidence: null,
          confidence_label: null,
          strategy: null,
        }));
  const timelineDuration =
    videoDurationSec > 0
      ? videoDurationSec
      : Math.max(0, ...timelineEvents.map((event) => Number(event.event_time) || 0));

  let autoActiveEventIndex: number | null = null;
  let autoActiveDelta = Number.POSITIVE_INFINITY;
  timelineEvents.forEach((event, index) => {
    const delta = Math.abs((Number(event.event_time) || 0) - currentVideoTime);
    if (delta <= EVENT_ACTIVE_WINDOW_SEC && delta < autoActiveDelta) {
      autoActiveDelta = delta;
      autoActiveEventIndex = index;
    }
  });

  const seekToEvent = (time: number) => {
    const video = predictedVideoRef.current;
    if (!video) return;
    video.pause();
    video.currentTime = time;
    setCurrentVideoTime(time);
  };

  const sortedAudioDecisionEvents = [...audioDecisionEvents].sort((a, b) => {
    const ta = Number(a.audio?.onset_time_sec ?? a.touch?.timestamp_sec ?? a.audio?.touch_time_sec ?? 0) || 0;
    const tb = Number(b.audio?.onset_time_sec ?? b.touch?.timestamp_sec ?? b.audio?.touch_time_sec ?? 0) || 0;
    return ta - tb;
  });

  const visibleAudioDecisionEvents = sortedAudioDecisionEvents.filter((event) =>
    useAudioAttackTimeline || DISPLAY_FINGER_TYPES.has(String(event.touch?.finger_type ?? '').toLowerCase()),
  );

  const audioStatusCounts = visibleAudioDecisionEvents.reduce<Record<string, number>>((acc, event) => {
    const status = String(event.audio?.status ?? 'unknown').toLowerCase();
    acc[status] = (acc[status] ?? 0) + 1;
    return acc;
  }, {});

  const audioNoteRows = visibleAudioDecisionEvents.flatMap((event, index) => {
    const status = String(event.audio?.status ?? 'unknown').toLowerCase();
    if (status !== 'strike') {
      return [];
    }
    const detectedHzValue = Number(event.audio?.f0_hz);
    const detectedHz =
      Number.isFinite(detectedHzValue) && detectedHzValue > 0 && detectedHzValue <= MAX_AUDIO_F0_HZ
        ? detectedHzValue
        : null;
    const targetHzValue = Number(event.audio?.target_frequency_hz);
    const centsValue = Number(event.audio?.cents_error);
    const pitchConfidenceValue = Number(event.audio?.pitch_conf);
    const decisionConfidenceValue = Number(event.decision?.confidence);
    const noteName = String(event.audio?.note_name ?? '').trim();
    const recognitionSource = String(event.audio?.recognition_source ?? 'unmatched');
    return [{
      eventId: event.event_id ?? `audio-note-${index}`,
      timeSec: Number(event.audio?.onset_time_sec ?? event.touch?.timestamp_sec ?? 0) || 0,
      noteName: noteName || 'Unmatched',
      detectedHz,
      targetHz: Number.isFinite(targetHzValue) && targetHzValue > 0 ? targetHzValue : null,
      centsError: Number.isFinite(centsValue) ? centsValue : null,
      pitchConfidence: Number.isFinite(pitchConfidenceValue) ? pitchConfidenceValue : null,
      decisionConfidence: Number.isFinite(decisionConfidenceValue) ? decisionConfidenceValue : 0,
      touchedStringId: event.touch?.touched_string_id ?? null,
      cvVibratedStringId: event.touch?.cv_vibrated_string_id ?? null,
      struckStringId: event.decision?.struck_string_id ?? event.audio?.matched_string_id ?? null,
      recognitionSource,
      status,
      recognized: noteName.length > 0,
      pitchMatched: recognitionSource.endsWith('pitch_match'),
      mappedFromCv: recognitionSource.startsWith('cv_vibration'),
    }];
  });

  const noteSummaryRows = Object.values(
    audioNoteRows
      .filter((row) => row.recognized)
      .reduce<Record<string, { noteName: string; count: number; targetHzTotal: number; targetHzCount: number; confidenceTotal: number }>>(
        (acc, row) => {
          const current = acc[row.noteName] ?? {
            noteName: row.noteName,
            count: 0,
            targetHzTotal: 0,
            targetHzCount: 0,
            confidenceTotal: 0,
          };
          current.count += 1;
          if (row.targetHz !== null) {
            current.targetHzTotal += row.targetHz;
            current.targetHzCount += 1;
          }
          current.confidenceTotal += row.pitchConfidence ?? row.decisionConfidence;
          acc[row.noteName] = current;
          return acc;
        },
        {},
      ),
  )
    .map((row) => ({
      noteName: row.noteName,
      count: row.count,
      targetHz: row.targetHzCount > 0 ? row.targetHzTotal / row.targetHzCount : null,
      averageConfidence: row.confidenceTotal / Math.max(row.count, 1),
    }))
    .sort((a, b) => b.count - a.count || a.noteName.localeCompare(b.noteName));

  const touchMappingRows =
    touchEvents.length > 0
      ? [...touchEvents]
          .filter((event) => DISPLAY_FINGER_TYPES.has(String(event.finger_type ?? '').toLowerCase()))
          .sort((a, b) => {
            const ta = Number(a.timestamp_sec ?? a.time_sec ?? 0) || 0;
            const tb = Number(b.timestamp_sec ?? b.time_sec ?? 0) || 0;
            return ta - tb;
          })
          .map((event, index) => ({
            eventId: `touch-${index}-${String(event.hand_side ?? event.hand ?? 'unknown')}-${String(event.finger_type ?? 'x')}`,
            timestampSec: Number(event.timestamp_sec ?? event.time_sec ?? 0) || 0,
            frameIndex:
              typeof event.frame_index === 'number' && Number.isFinite(event.frame_index) ? event.frame_index : null,
            handSide: String(event.hand_side ?? event.hand ?? 'unknown'),
            fingerType: String(event.finger_type ?? '-'),
            touchedStringId:
              typeof (event.touched_string_id ?? event.string_id) === 'number' &&
              Number.isFinite(Number(event.touched_string_id ?? event.string_id))
                ? Number(event.touched_string_id ?? event.string_id)
                : null,
            touchConf:
              typeof event.touch_conf === 'number' && Number.isFinite(event.touch_conf) ? event.touch_conf : null,
            distancePx:
              typeof event.distance_px === 'number' && Number.isFinite(event.distance_px) ? event.distance_px : null,
          }))
      : visibleAudioDecisionEvents.length > 0
      ? visibleAudioDecisionEvents.filter((event) => event.touch?.timestamp_sec != null).map((event) => ({
          eventId: event.event_id ?? '',
          timestampSec: Number(event.touch?.timestamp_sec ?? event.audio?.touch_time_sec ?? 0) || 0,
          frameIndex:
            typeof event.touch?.frame_index === 'number' && Number.isFinite(event.touch.frame_index)
              ? event.touch.frame_index
              : null,
          handSide: String(event.touch?.hand_side ?? 'right'),
          fingerType: String(event.touch?.finger_type ?? '-'),
          touchedStringId:
            typeof event.touch?.touched_string_id === 'number' && Number.isFinite(event.touch.touched_string_id)
              ? event.touch.touched_string_id
              : null,
          touchConf:
            typeof event.touch?.touch_conf === 'number' && Number.isFinite(event.touch.touch_conf)
              ? event.touch.touch_conf
              : null,
          distancePx:
            typeof event.touch?.distance_px === 'number' && Number.isFinite(event.touch.distance_px)
              ? event.touch.distance_px
              : null,
        }))
      : ([] as Array<{
          eventId: string;
          timestampSec: number;
          frameIndex: number | null;
          handSide: string;
          fingerType: string;
          touchedStringId: number | null;
          touchConf: number | null;
          distancePx: number | null;
        }>);

  const startOver = () => {
    setQueryParams({}, { replace: true });
    clearActivePredictionJob();
    resetPredictionOutput();
    setActiveJobFileName(null);
    setStatus('idle');
    window.scrollTo({ top: 0 });
  };

  return (
    <div className="relative min-h-screen">
      <WorkspaceBackground />
      <SiteNav />

      <main id="analyzer" className="relative z-10 mx-auto max-w-6xl space-y-6 px-4 pb-16 pt-[6.5rem] sm:px-6 md:space-y-9 md:pb-24 md:pt-32">
        <header className="flex flex-col items-start gap-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h1 className="text-balance font-display text-[clamp(2.5rem,5vw,4rem)] font-medium leading-[1.05] tracking-tight">
              {status === 'complete' ? 'Performance analysis' : 'Analyze a performance'}
            </h1>
            <p className="mt-3 max-w-2xl text-sm leading-6 text-foreground/80 sm:text-base">
              {status === 'complete'
                ? 'Review your generated notes and the details of each detected pluck.'
                : status !== 'idle'
                  ? 'We’re checking the movement of the strings against the recorded sound.'
                  : 'Choose a saung-gauk recording to see which strings were played and when.'}
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <Link to="/ground-truth" className="button-glass px-4 sm:px-6">
              Label ground truth
              <ArrowUpRight className="size-4" aria-hidden="true" />
            </Link>
            {status === 'complete' && (
              <button type="button" onClick={startOver} className="button-primary px-4 sm:px-6">
                New analysis
              </button>
            )}
          </div>
        </header>

        {errorMessage && (
          <div role="alert" className="glass-strong flex items-center gap-3 rounded-2xl p-5 text-sm text-destructive">
            <CircleAlert className="size-5 shrink-0" aria-hidden="true" />
            <span className="min-w-0 break-words">{errorMessage}</span>
            {activeJobId && <button type="button" className="button-glass ml-auto" onClick={startOver}>Back to videos</button>}
          </div>
        )}

        {status !== 'complete' && (
          <section ref={sourcePanel} className="glass space-y-5 rounded-[2rem] p-3 sm:p-5 lg:p-6">
            {status === 'idle' && dataset && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                {videos.length > 0 && !modelMissing && (
                  <div role="group" aria-label="Video source" className="source-switch relative isolate grid grid-cols-2 rounded-full p-1">
                    <GlassLens active={source === 'dataset' ? 0 : 1} count={2} />
                    {(['dataset', 'upload'] as const).map(option => (
                      <button
                        key={option}
                        type="button"
                        aria-pressed={source === option}
                        className="flex min-h-10 items-center justify-center gap-2 whitespace-nowrap rounded-full px-3 text-[13px] font-medium transition-colors hover:text-[var(--brass)] max-[365px]:gap-1 max-[365px]:px-2 sm:px-5 sm:text-sm"
                        onClick={() => {
                          if (source !== option) {
                            previousHeight.current = sourcePanel.current?.getBoundingClientRect().height ?? 0;
                            setSource(option);
                          }
                          setErrorMessage(null);
                        }}
                      >
                        {option === 'dataset' ? (
                          <><FolderOpen size={16} aria-hidden="true" /> Dataset <span className="text-muted-foreground">{videos.length}</span></>
                        ) : (
                          <><Upload size={16} aria-hidden="true" /> Upload video</>
                        )}
                      </button>
                    ))}
                  </div>
                )}
                <div className="flex items-center gap-2 px-2 text-xs font-medium text-muted-foreground">
                  {dataset === 'unavailable' || modelMissing ? (
                    <span>{dataset === 'unavailable' ? 'Dataset unavailable' : 'Harp model missing'}</span>
                  ) : (
                    <><span aria-hidden="true" className="size-2 rounded-full bg-emerald-700 ring-4 ring-emerald-800/10" /> Analyzer ready</>
                  )}
                  <button
                    type="button"
                    aria-label="Refresh dataset"
                    title="Refresh dataset"
                    className="grid size-8 place-items-center rounded-full hover:bg-white/50"
                    onClick={() => { setDataset(null); setErrorMessage(null); }}
                  >
                    <RefreshCw size={15} aria-hidden="true" />
                  </button>
                </div>
              </div>
            )}
            {status === 'idle' && !dataset ? (
              <p role="status" className="grid min-h-80 place-items-center text-sm text-muted-foreground">Loading recordings…</p>
            ) : status === 'idle' && modelMissing ? (
              <p role="alert" className="p-5 text-sm">The analyzer needs the trained harp model. Refresh after the model is installed.</p>
            ) : status === 'idle' && showDataset ? (
              <DatasetPicker
                videos={videos}
                apiBase={API_BASE_URL}
                onAnalyze={(video, start, seconds) => startAnalysis({ video, start, seconds })}
              />
            ) : (
              <div className="grid gap-6 lg:grid-cols-[1.45fr_1fr] lg:gap-10">
                {status === 'idle' ? (
                  <VideoUploadZone onUpload={startAnalysis} onError={setErrorMessage} />
                ) : (
                  <SoundWaveLoader
                    status={status}
                    fileName={activeJobFileName}
                    stage={progress?.stage}
                    framesProcessed={progress?.frames_processed}
                    framesTotal={progress?.frames_total}
                  />
                )}
                <aside className="analyzer-enter self-center px-3 pb-4 pt-1 sm:px-4 lg:py-5 lg:pl-0">
                  <h2 className="font-display text-3xl font-medium tracking-tight">How it works</h2>
                  <ol className="mt-6 space-y-5">
                    {analyzerSteps.map(({ icon: Icon, title, text }) => (
                      <li key={title} className="flex items-start gap-3.5">
                        <span className="analyzer-icon grid size-10 shrink-0 place-items-center rounded-full border border-white/80 text-[color:var(--brass)]">
                          <Icon className="size-5" strokeWidth={1.65} aria-hidden="true" />
                        </span>
                        <div>
                          <h3 className="text-sm font-semibold">{title}</h3>
                          <p className="mt-1 text-sm leading-5 text-muted-foreground">{text}</p>
                        </div>
                      </li>
                    ))}
                  </ol>
                  <p className="mt-6 border-t border-primary/15 pt-5 text-xs leading-5 text-muted-foreground">
                    The accurate profile runs YOLO on every frame and checks up to {ACCURATE_MODE_MAX_STRIKE_EVENTS} touches against the audio.
                  </p>
                </aside>
              </div>
            )}
          </section>
        )}

        {status === 'complete' && <div className="space-y-6">
          {!predictedVideoUrl && (
            <div className="glass-strong rounded-[1.75rem] p-4 sm:p-6">
              <div className="rounded-xl border border-amber-700/30 bg-amber-500/10 p-4">
                <h2 className="text-lg font-semibold text-amber-900">
                  The annotated video is unavailable
                </h2>
                <p className="mt-2 text-sm text-amber-900">
                  The analysis finished without a video link. You can still review any notes below.
                </p>
              </div>

              {activeJobFileName && (
                <p className="mt-4 truncate text-xs text-muted-foreground">
                  {activeJobFileName}
                </p>
              )}

              {predictionDebugSummary && (
                <div className="mt-4 grid gap-3 md:grid-cols-2">
                  <div className="rounded-xl border border-border/70 bg-white/35 p-4 text-xs">
                    <p className="font-medium text-foreground/90">Response Diagnostics</p>
                    <p className="mt-2 text-muted-foreground">
                      <code>predicted_video_url</code> (raw):{' '}
                      <span className="break-all text-foreground/90">
                        {predictionDebugSummary.predictedVideoUrlRaw ?? 'null / missing'}
                      </span>
                    </p>
                    <p className="mt-1 text-muted-foreground">
                      frames_processed: {predictionDebugSummary.framesProcessed ?? 'unknown'}
                    </p>
                    <p className="mt-1 text-muted-foreground">
                      strike_results_count: {predictionDebugSummary.strikeResultsCount}
                    </p>
                    <p className="mt-2 text-muted-foreground">Response keys:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.responseKeys.join(', ') || '(none)'}
                    </p>
                  </div>

                  <div className="rounded-xl border border-border/70 bg-white/35 p-4 text-xs">
                    <p className="font-medium text-foreground/90">Generated Event Files</p>
                    <p className="mt-2 text-muted-foreground">right decision events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightDecisionEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">right strike events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightStrikeEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">right audio decision events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightAudioDecisionEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">right audio strike events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightAudioStrikeEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">right AV decision events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightAvDecisionEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">right AV strike events JSON:</p>
                    <p className="mt-1 break-all text-xs text-foreground/85">
                      {predictionDebugSummary.rightAvStrikeEventsJsonPath ?? 'not provided'}
                    </p>
                    <p className="mt-2 text-muted-foreground">
                      right audio decision events (inline): {predictionDebugSummary.rightAudioDecisionEventsCount}
                    </p>
                  </div>
                </div>
              )}
            </div>
          )}

          {predictedVideoUrl && (
            <section className="glass-strong rounded-[1.75rem] p-4 sm:p-6">
              <div className="mb-5 flex flex-wrap items-center justify-between gap-4">
                <div className="min-w-0">
                  <h2 className="mb-1 font-display text-3xl font-medium">Annotated video</h2>
                  <p className="truncate text-sm text-muted-foreground">{activeJobFileName}</p>
                </div>
                <dl className="glass flex divide-x divide-primary/10 rounded-2xl py-2">
                  {[
                    { label: 'Frames', value: predictionDebugSummary?.framesProcessed },
                    { label: 'Touches', value: touchEvents.length },
                    { label: 'Plucks', value: usingAvStrikeTimeline ? sortedAvStrikeEvents.length : vibrationEvents.length },
                  ].map(({ label, value }) => value != null && (
                    <div className="flex min-w-20 flex-col-reverse items-center gap-0.5 px-3 sm:min-w-24" key={label}>
                      <dt className="text-xs text-muted-foreground">{label}</dt>
                      <dd className="text-lg font-semibold tabular-nums">{value.toLocaleString()}</dd>
                    </div>
                  ))}
                </dl>
              </div>

              <div className={timelineEvents.length ? 'grid gap-5 lg:grid-cols-[1.85fr_minmax(20rem,1fr)]' : ''}>
                <video
                  ref={predictedVideoRef}
                  src={predictedVideoUrl}
                  className="aspect-video max-h-[65vh] w-full rounded-2xl bg-stone-950"
                  aria-label="Annotated performance"
                  controls
                  playsInline
                  preload="metadata"
                  onLoadedMetadata={(event) => {
                    setVideoDurationSec(Number(event.currentTarget.duration) || 0);
                    setCurrentVideoTime(Number(event.currentTarget.currentTime) || 0);
                  }}
                  onTimeUpdate={(event) => {
                    setCurrentVideoTime(Number(event.currentTarget.currentTime) || 0);
                  }}
                  onSeeked={(event) => {
                    setCurrentVideoTime(Number(event.currentTarget.currentTime) || 0);
                  }}
                  onError={() => setVideoLoadError('This browser could not play the annotated video. Try downloading the MP4.')}
                />
                {timelineEvents.length > 0 && (
                  <PerformanceTimeline
                    events={timelineEvents}
                    active={autoActiveEventIndex}
                    duration={timelineDuration}
                    time={currentVideoTime}
                    onSeek={seekToEvent}
                    summary={useAudioAttackTimeline
                      ? `${sortedAvStrikeEvents.length} assigned · ${estimatedAttacks.length} estimated${unknownAttacks.length ? ` · ${unknownAttacks.length} unresolved` : ''}`
                      : `${timelineEvents.length} ${usingAvStrikeTimeline ? 'plucks' : 'vibrations'}`}
                  />
                )}
              </div>
              {videoLoadError && (
                <p role="alert" className="mt-3 text-sm text-destructive">{videoLoadError}</p>
              )}
              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <p className="text-xs text-muted-foreground">
                  {timelineEvents.length > 0 && 'Select a marker or event to jump to that moment. '}
                  {visualReleaseCount > 0 && `${visualReleaseCount} assigned using visible finger releases.`}
                </p>
                <a className="button-glass h-10 px-4 text-xs" href={predictedVideoUrl} download="harp-analysis.mp4">
                  <Download size={15} aria-hidden="true" /> Download video
                </a>
              </div>

              {useAudioAttackTimeline && !predictionDebugSummary?.tuningCalibrated && (
                <p className="mt-3 text-xs text-muted-foreground">
                  Pitch labels are provisional until a measured tuning table is loaded for this harp.
                </p>
              )}
              {useAudioAttackTimeline && timelineEvents.length === 0 && (
                <p className="mt-3 text-xs text-muted-foreground">No note attacks were detected in the audio.</p>
              )}
            </section>
          )}

          <MusicalNotesDisplay alternatingSlots={alternatingOnOffSlots} />

          {predictedVideoUrl && (
            <section className="glass-strong rounded-[1.75rem] p-4 sm:p-6">
              <h2 className="font-display text-3xl font-medium">
                <button type="button" aria-expanded={showDetails} aria-controls="analysis-details"
                  onClick={() => setShowDetails(value => !value)}
                  className="flex w-full items-center justify-between gap-4 text-left">
                  Analysis details
                  <ChevronDown className={`size-5 transition-transform ${showDetails ? 'rotate-180' : ''}`} aria-hidden="true" />
                </button>
              </h2>
              <div id="analysis-details" hidden={!showDetails}>
              {showDetails && <>
              {predictionDebugSummary && (
                <div className="mt-4 rounded-xl border border-border/70 bg-white/35 p-4 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <p className="font-medium text-foreground/90">Audio mapping diagnostics</p>
                    <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        audio decisions: {predictionDebugSummary.rightAudioDecisionEventsCount}
                      </span>
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        audio strikes: {predictionDebugSummary.rightAudioStrikeEventsCount}
                      </span>
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        av strikes: {predictionDebugSummary.rightAvStrikeEventsCount}
                      </span>
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        mode: {predictionDebugSummary.fusionMode ?? 'unknown'}
                      </span>
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        audio: {predictionDebugSummary.audioDecisionMode ?? 'unknown'}
                      </span>
                      <span className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                        snapshots: {predictionDebugSummary.analysisDebugSnapshotCount}
                      </span>
                    </div>
                  </div>

                  {predictionDebugSummary.analysisDebugReportUrl && (
                    <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-primary/20 bg-accent/40 p-3">
                      <div>
                        <p className="text-primary">Debug report generated</p>
                        <p className="mt-1 text-xs text-muted-foreground">
                          Includes conflict rows, pitch failures, timing, and frame snapshots.
                        </p>
                      </div>
                      <a
                        href={predictionDebugSummary.analysisDebugReportUrl}
                        target="_blank"
                        rel="noreferrer"
                        className="button-glass"
                      >
                        Open Report
                      </a>
                    </div>
                  )}

                  {Object.keys(predictionDebugSummary.analysisDebugFlagCounts).length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-2 text-xs text-muted-foreground">
                      {Object.entries(predictionDebugSummary.analysisDebugFlagCounts)
                        .sort((a, b) => b[1] - a[1])
                        .slice(0, 8)
                        .map(([flag, count]) => (
                          <span key={flag} className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                            {flag.replace(/_/g, ' ')}: {count}
                          </span>
                        ))}
                    </div>
                  )}

                  {(predictionDebugSummary.audioPostprocessError || predictionDebugSummary.audioExtractionError) ? (
                    <div className="mt-3 rounded-lg border border-amber-700/30 bg-amber-500/10 p-3">
                      <p className="text-amber-900">
                        Audio mapping did not fully run for this response.
                      </p>
                      {predictionDebugSummary.audioPostprocessError && (
                        <p className="mt-1 break-all text-xs text-amber-900">
                          postprocess error: {predictionDebugSummary.audioPostprocessError}
                        </p>
                      )}
                      {predictionDebugSummary.audioExtractionError && (
                        <p className="mt-1 break-all text-xs text-amber-900">
                          audio error: {predictionDebugSummary.audioExtractionError}
                        </p>
                      )}
                    </div>
                  ) : predictionDebugSummary.rightAudioDecisionEventsCount === 0 ? (
                    <div className="mt-3 rounded-lg border border-rose-300/20 bg-rose-500/10 p-3 text-rose-900">
                      No audio matches were found for this recording.
                    </div>
                  ) : (
                    <div className="mt-3 rounded-lg border border-emerald-700/20 bg-emerald-500/10 p-3 text-emerald-900">
                      Audio matching finished. Review the string assignments below.
                    </div>
                  )}
                </div>
              )}

              {touchMappingRows.length > 0 && (
                <div className="mt-4 rounded-xl border border-border/70 bg-white/35 p-4">
                  <div className="mb-2 flex items-center justify-between gap-3">
                    <p className="text-sm font-semibold">
                      Touch mapping results ({touchMappingRows.length})
                    </p>
                    <p className="text-xs text-muted-foreground">
                      Showing only right thumb/index and left thumb touch events
                    </p>
                  </div>

                  <div className="max-h-44 space-y-2 overflow-y-auto pr-1">
                    {touchMappingRows.slice(0, 160).map((row, index) => {
                      const isNearTime = Math.abs(row.timestampSec - currentVideoTime) <= EVENT_ACTIVE_WINDOW_SEC;
                      return (
                        <button
                          key={`touch-row-${row.eventId || index}`}
                          type="button"
                          onClick={() => {
                            const video = predictedVideoRef.current;
                            if (video) {
                              video.currentTime = row.timestampSec;
                              setCurrentVideoTime(row.timestampSec);
                              video.pause();
                            }
                          }}
                          className={`flex w-full flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-left text-xs transition-colors ${
                            isNearTime ? 'bg-primary/10 ring-1 ring-primary/30' : 'bg-primary/5 hover:bg-primary/10'
                          }`}
                          title={`Jump to touch event at ${formatSeconds(row.timestampSec)}`}
                        >
                          <span className="flex items-center gap-2">
                            <span className="h-2 w-2 rounded-full bg-primary" />
                            <span className="font-medium">{formatSeconds(row.timestampSec)}</span>
                            <span className="text-muted-foreground">
                              {row.handSide} {row.fingerType} touched s{row.touchedStringId ?? '?'}
                            </span>
                          </span>
                          <span className="text-muted-foreground">
                            f{row.frameIndex ?? '?'} | conf {row.touchConf?.toFixed(2) ?? '-'} | d {row.distancePx?.toFixed(1) ?? '-'}px
                          </span>
                        </button>
                      );
                    })}
                    {touchMappingRows.length > 160 && (
                      <p className="px-1 text-xs text-muted-foreground">
                        Showing first 160 touch mapping rows.
                      </p>
                    )}
                  </div>
                </div>
              )}

              {audioNoteRows.length > 0 && (
                <div className="mt-4 space-y-4 rounded-xl border border-border/70 bg-white/35 p-4">
                  <div className="flex flex-wrap items-end justify-between gap-3">
                    <div>
                      <p className="text-sm font-semibold text-foreground">Audio strike notes</p>
                      <p className="mt-1 text-xs text-muted-foreground">
                        Audio confirms when a note begins. The vibrating string identifies the note. Pitch estimates above {MAX_AUDIO_F0_HZ} Hz are discarded.
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
                      <span className="rounded-full border border-primary/20 bg-primary/5 px-2 py-1">
                        strikes: {audioNoteRows.length}
                      </span>
                      <span className="rounded-full border border-emerald-700/20 bg-emerald-600/10 px-2 py-1">
                        notes shown: {audioNoteRows.filter((row) => row.recognized).length}
                      </span>
                      <span className="rounded-full border border-primary/20 bg-primary/5 px-2 py-1">
                        pitch matched: {audioNoteRows.filter((row) => row.pitchMatched).length}
                      </span>
                    </div>
                  </div>

                  <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_20rem]">
                    <div className="h-72 min-w-0 rounded-xl border border-border/70 bg-white/40 p-3">
                      <ResponsiveContainer width="100%" height="100%">
                        <LineChart data={audioNoteRows} margin={{ top: 12, right: 18, left: 4, bottom: 8 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="hsl(var(--border))" />
                          <XAxis
                            dataKey="timeSec"
                            type="number"
                            domain={['dataMin', 'dataMax']}
                            tickFormatter={(value) => `${Number(value).toFixed(1)}s`}
                            stroke="hsl(var(--muted-foreground))"
                            fontSize={11}
                          />
                          <YAxis
                            domain={[0, MAX_AUDIO_F0_HZ]}
                            tickFormatter={(value) => `${Math.round(Number(value))}`}
                            stroke="hsl(var(--muted-foreground))"
                            fontSize={11}
                            width={46}
                            label={{ value: 'Hz', angle: -90, position: 'insideLeft', fill: 'hsl(var(--muted-foreground))' }}
                          />
                          <Tooltip
                            contentStyle={{
                              background: 'hsl(var(--card))',
                              border: '1px solid hsl(var(--border))',
                              borderRadius: '10px',
                              fontSize: '12px',
                            }}
                          />
                          <Legend wrapperStyle={{ fontSize: '11px' }} />
                          <Line
                            type="monotone"
                            dataKey="detectedHz"
                            name="Detected Hz"
                            stroke="#9b5324"
                            strokeWidth={2}
                            dot={{ r: 3, fill: '#9b5324' }}
                          />
                          <Line
                            type="stepAfter"
                            dataKey="targetHz"
                            name="Target Hz"
                            stroke="#306359"
                            strokeWidth={1.5}
                            strokeDasharray="5 4"
                            connectNulls={false}
                            dot={{ r: 2, fill: '#306359' }}
                          />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>

                    <div className="overflow-hidden rounded-xl border border-border/70 bg-white/40">
                      <div className="border-b border-border/70 px-3 py-2">
                        <p className="text-sm font-semibold">Recognized-note summary</p>
                      </div>
                      <div className="max-h-64 overflow-auto">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 bg-card text-muted-foreground">
                            <tr>
                              <th className="px-3 py-2 font-medium">Note</th>
                              <th className="px-3 py-2 text-right font-medium">Count</th>
                              <th className="px-3 py-2 text-right font-medium">Target Hz</th>
                              <th className="px-3 py-2 text-right font-medium">Conf.</th>
                            </tr>
                          </thead>
                          <tbody>
                            {noteSummaryRows.map((row) => (
                              <tr key={`note-summary-${row.noteName}`} className="border-t border-border/60">
                                <td className="px-3 py-2 font-semibold text-primary">{row.noteName}</td>
                                <td className="px-3 py-2 text-right">{row.count}</td>
                                <td className="px-3 py-2 text-right">{row.targetHz?.toFixed(2) ?? '-'}</td>
                                <td className="px-3 py-2 text-right">{row.averageConfidence.toFixed(2)}</td>
                              </tr>
                            ))}
                            {noteSummaryRows.length === 0 && (
                              <tr>
                                <td colSpan={4} className="px-3 py-6 text-center text-muted-foreground">
                                  No audio strike notes were available.
                                </td>
                              </tr>
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>

                  <div className="overflow-hidden rounded-xl border border-border/70 bg-white/40">
                    <div className="max-h-72 overflow-auto">
                      <table className="w-full min-w-[860px] text-left text-xs">
                        <thead className="sticky top-0 bg-card text-muted-foreground">
                          <tr>
                            <th className="px-3 py-2 font-medium">Time</th>
                            <th className="px-3 py-2 font-medium">Note</th>
                            <th className="px-3 py-2 text-right font-medium">Detected Hz</th>
                            <th className="px-3 py-2 text-right font-medium">Target Hz</th>
                            <th className="px-3 py-2 text-right font-medium">Cents</th>
                            <th className="px-3 py-2 text-right font-medium">String</th>
                            <th className="px-3 py-2 text-right font-medium">Pitch conf.</th>
                            <th className="px-3 py-2 font-medium">Result</th>
                          </tr>
                        </thead>
                        <tbody>
                          {audioNoteRows.slice(0, 500).map((row) => (
                            <tr key={`pitch-row-${row.eventId}`} className="border-t border-border/60 hover:bg-primary/5">
                              <td className="px-3 py-2">
                                <button
                                  type="button"
                                  className="font-medium text-primary hover:underline"
                                  onClick={() => {
                                    const video = predictedVideoRef.current;
                                    if (video) {
                                      video.currentTime = row.timeSec;
                                      setCurrentVideoTime(row.timeSec);
                                      video.pause();
                                    }
                                  }}
                                >
                                  {formatSeconds(row.timeSec)}
                                </button>
                              </td>
                              <td className={`px-3 py-2 font-semibold ${row.recognized ? 'text-emerald-900' : 'text-amber-900'}`}>
                                {row.noteName}
                              </td>
                              <td className="px-3 py-2 text-right tabular-nums">{row.detectedHz?.toFixed(2) ?? '-'}</td>
                              <td className="px-3 py-2 text-right tabular-nums">{row.targetHz?.toFixed(2) ?? '-'}</td>
                              <td className="px-3 py-2 text-right tabular-nums">
                                {row.centsError !== null ? `${row.centsError > 0 ? '+' : ''}${row.centsError.toFixed(1)}` : '-'}
                              </td>
                              <td className="px-3 py-2 text-right">s{row.struckStringId ?? row.touchedStringId ?? '?'}</td>
                              <td className="px-3 py-2 text-right tabular-nums">
                                {row.pitchConfidence?.toFixed(2) ?? '-'}
                              </td>
                              <td className="px-3 py-2">
                                <span className={`rounded-full border px-2 py-0.5 text-[10px] ${
                                  row.recognized
                                    ? 'border-emerald-700/30 bg-emerald-600/10 text-emerald-900'
                                    : 'border-amber-700/30 bg-amber-500/10 text-amber-900'
                                }`}>
                                  {row.pitchMatched
                                    ? 'CV + pitch'
                                    : row.mappedFromCv
                                      ? 'CV vibration map'
                                      : row.recognized
                                        ? 'string tuning map'
                                      : row.status.replace(/_/g, ' ')}
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              )}

              {visibleAudioDecisionEvents.length > 0 && (
                <div className="mt-4 rounded-xl border border-border/70 bg-white/35 p-4">
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <p className="text-sm font-semibold">
                        Audio mapping results ({visibleAudioDecisionEvents.length})
                      </p>
                      <p className="text-xs text-muted-foreground">
                        Audio onset-based decision for right thumb/index only
                      </p>
                    </div>
                    <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
                      {Object.entries(audioStatusCounts).slice(0, 8).map(([status, count]) => (
                        <span key={`audio-status-${status}`} className="rounded-full border border-border/70 bg-primary/5 px-2 py-1">
                          {status}: {count}
                        </span>
                      ))}
                    </div>
                  </div>

                  <div className="max-h-52 space-y-2 overflow-y-auto pr-1">
                    {visibleAudioDecisionEvents.slice(0, 160).map((event, index) => {
                      const touchTime = Number((useAudioAttackTimeline ? event.audio?.onset_time_sec : null) ?? event.touch?.timestamp_sec ?? event.audio?.touch_time_sec ?? 0) || 0;
                      const status = String(event.audio?.status ?? 'unknown').toLowerCase();
                      const isStrike = status === 'strike';
                      const estimatedStringId = event.audio?.estimated_string_id;
                      const isNearTime = Math.abs(touchTime - currentVideoTime) <= EVENT_ACTIVE_WINDOW_SEC;
                      const touchedStringId = event.touch?.touched_string_id ?? null;
                      const decidedStringId = event.decision?.struck_string_id ?? event.audio?.matched_string_id ?? null;
                      const confidence = Number(event.decision?.confidence ?? 0) || 0;
                      const onsetScore = event.audio?.onset_score;
                      const noteName = String(event.audio?.note_name ?? '').trim();
                      const detectedHzValue = Number(event.audio?.f0_hz);
                      const detectedHz =
                        Number.isFinite(detectedHzValue) &&
                        detectedHzValue > 0 &&
                        detectedHzValue <= MAX_AUDIO_F0_HZ
                          ? detectedHzValue
                          : null;
                      const badgeClass = isStrike
                        ? 'border-emerald-700/40 bg-emerald-500/10 text-emerald-900'
                        : status === 'no_audio'
                          ? 'border-rose-300/30 bg-rose-500/10 text-rose-900'
                          : 'border-amber-700/30 bg-amber-500/10 text-amber-900';
                      return (
                        <button
                          key={`audio-row-${event.event_id ?? index}`}
                          type="button"
                          onClick={() => {
                            const video = predictedVideoRef.current;
                            if (video) {
                              video.currentTime = touchTime;
                              setCurrentVideoTime(touchTime);
                              video.pause();
                            }
                          }}
                          className={`flex w-full flex-wrap items-center justify-between gap-2 rounded-xl px-3 py-2.5 text-left text-xs transition-colors ${
                            isNearTime ? 'bg-primary/15 ring-1 ring-primary/35' : 'bg-primary/5 hover:bg-primary/10'
                          }`}
                          title={`Jump to audio mapping event at ${formatSeconds(touchTime)}`}
                        >
                          <span className="flex min-w-0 items-center gap-2">
                            <span className={`h-2 w-2 rounded-full ${isStrike ? 'bg-emerald-700' : 'bg-amber-600'}`} />
                            <span className="font-medium">{formatSeconds(touchTime)}</span>
                            <span className="text-muted-foreground truncate">
                              touch s{touchedStringId ?? '?'} {'->'} audio {isStrike ? `s${decidedStringId ?? '?'}`
                                : estimatedStringId != null ? `estimated s${estimatedStringId}` : 'no strike'}
                              {noteName ? ` | ${noteName}` : ''}
                            </span>
                            <span className={`rounded-full border px-2 py-0.5 ${badgeClass}`}>
                              {status === 'estimated_string' ? 'estimate' : status}
                            </span>
                          </span>
                          <span className="text-muted-foreground">
                            {detectedHz !== null ? `${detectedHz.toFixed(2)} Hz | ` : ''}
                            onset {typeof onsetScore === 'number' ? onsetScore.toFixed(2) : '-'} | conf {confidence.toFixed(2)}
                          </span>
                        </button>
                      );
                    })}
                    {visibleAudioDecisionEvents.length > 160 && (
                      <p className="px-1 text-xs text-muted-foreground">
                        Showing first 160 audio mapping rows.
                      </p>
                    )}
                  </div>
                </div>
              )}

              <p className="mt-3 break-words text-xs text-muted-foreground">
                Model <code>harp_pose_v11m_prepped/weights/best.pt</code>
              </p>
              {predictionDebugSummary?.handBackend && (
                <p className="mt-2 text-xs text-muted-foreground">
                  {predictionDebugSummary.handBackend === 'spark' && 'Hand tracking on DGX Spark GPU'}
                  {predictionDebugSummary.handBackend === 'hybrid' && 'Hand tracking on DGX Spark GPU and local CPU'}
                  {predictionDebugSummary.handBackend === 'local' && (
                    predictionDebugSummary.handInferenceSec === null
                      ? 'Hand tracking on local CPU'
                      : 'Hand tracking on local CPU (Spark fallback)'
                  )}
                  {predictionDebugSummary.handBackend === 'disabled' && 'Hand tracking disabled'}
                  {predictionDebugSummary.handInferenceSec !== null && (
                    ` · Spark hand inference ${predictionDebugSummary.handInferenceSec.toFixed(1)} s`
                  )}
                </p>
              )}

              {(outputCodec || inputHasAudioTrack !== null || hasAudioTrack !== null) && (
                <p className="mt-2 text-xs text-muted-foreground">
                  Output codec: {outputCodec ?? 'unknown'} | Input audio: {inputHasAudioTrack === null ? 'unknown' : inputHasAudioTrack ? 'yes' : 'no'} | Output audio: {hasAudioTrack === null ? 'unknown' : hasAudioTrack ? 'yes' : 'no'}
                </p>
              )}

              <p className="mt-2 text-xs text-muted-foreground">
                KSY notes: {ksyNotes.length} | Raw touch events: {touchEvents.length}
              </p>
              </>}
              </div>
            </section>
          )}

          <div className="flex justify-center">
            <button type="button" onClick={startOver} className="button-primary">
              Analyze another video
            </button>
          </div>
        </div>}
      </main>
    </div>
  );
};

export default Index;
