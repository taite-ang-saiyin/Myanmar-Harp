import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import Home from '@/pages/Home';
import Analyzer from '@/pages/Index';

const routerOptions = { v7_relativeSplatPath: true, v7_startTransition: true };

const datasetVideos = [
  { id: 'long', name: 'recital.mp4', duration: 212, bytes: 2100000000 },
  { id: 'short', name: 'practice.mov', duration: 14, bytes: 135000000 },
];

function renderAnalyzer(request: ReturnType<typeof vi.fn>, videos: typeof datasetVideos = [], modelReady = true) {
  vi.stubGlobal('fetch', (url: string, ...args: unknown[]) => (
    url.endsWith('/api/dataset')
      ? Promise.resolve(Response.json({ videos, model_ready: modelReady }))
      : request(url, ...args)
  ));
  render(<MemoryRouter initialEntries={['/analyzer']} future={routerOptions}><Analyzer /></MemoryRouter>);
}

afterEach(() => {
  localStorage.clear();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it('loads the performance clip on demand and closes it before continuing', async () => {
  const { container } = render(<MemoryRouter future={routerOptions}><Home /></MemoryRouter>);
  expect(container.querySelector('video')).toBeNull();
  expect(screen.getByRole('img', { name: /saung-gauk on its stand/ })).toHaveAttribute('src', '/saung-hero.webp');
  expect(screen.getByRole('link', { name: 'Analyze video' })).toHaveAttribute('href', '/analyzer');
  expect(screen.getByRole('link', { name: 'How it works' })).toHaveAttribute('href', '#workflow');
  expect(screen.getByRole('link', { name: 'Open analyzer' })).toHaveAttribute('href', '/analyzer');
  expect(container.querySelector('a[href="/demo"]')).toBeNull();

  fireEvent.click(screen.getByRole('button', { name: /Watch a 10-second/ }));
  const dialog = await screen.findByRole('dialog', { name: 'Saung-gauk performance' });
  expect(dialog.querySelector('video')).toHaveAttribute('controls');
  fireEvent.click(screen.getByRole('button', { name: 'Close' }));
  await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());

  fireEvent.click(screen.getByRole('button', { name: /System architecture/ }));
  expect(await screen.findByRole('link', { name: /Open full diagram/ })).toHaveAttribute('href', '/system-architecture-transparent.png');
});

it('animates a string on pointer entry and skips that effect when reduced motion is requested', () => {
  const { container } = render(<MemoryRouter future={routerOptions}><Home /></MemoryRouter>);
  const path = container.querySelector('.hero-strings path')!;
  const target = container.querySelector('.hero-strings line')!;
  const animate = vi.fn();
  Object.assign(path, { animate, getAnimations: () => [] });
  fireEvent.pointerOver(target);
  expect(animate).toHaveBeenCalledOnce();
  vi.spyOn(window, 'matchMedia').mockReturnValue({ matches: true } as MediaQueryList);
  fireEvent.pointerOut(target);
  fireEvent.pointerOver(target);
  expect(animate).toHaveBeenCalledOnce();
});

it('keeps the workflow illustration and the active step in sync', async () => {
  render(<MemoryRouter future={routerOptions}><Home /></MemoryRouter>);
  const expectStep = (name: RegExp, number: number) => {
    expect(screen.getByRole('button', { name })).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('region', { name: /From a pluck/ }).querySelector('img:not([alt=""])'))
      .toHaveAttribute('src', `/workflow/step-${number}.webp`);
  };
  expectStep(/Choose a recording/, 1);
  fireEvent.click(screen.getByRole('button', { name: 'Previous step' }));
  expectStep(/Review the notes/, 5);
  fireEvent.click(screen.getByRole('button', { name: 'Next step' }));
  expectStep(/Choose a recording/, 1);
  fireEvent.click(screen.getByRole('button', { name: /Follow the fingertips/ }));
  expectStep(/Follow the fingertips/, 3);
  expect(screen.getByRole('link', { name: 'Back to top' })).toHaveAttribute('href', '#home');
});

it('pauses the sample and carries the selected time into the expanded video', async () => {
  const { container } = render(<MemoryRouter future={routerOptions}><Home /></MemoryRouter>);
  const audio = container.querySelector('audio')!;
  expect(audio.preload).toBe('none');
  const play = vi.spyOn(audio, 'play').mockResolvedValue(undefined);
  const pause = vi.spyOn(audio, 'pause').mockImplementation(() => undefined);
  fireEvent.click(screen.getByRole('button', { name: 'Play saung-gauk audio' }));
  expect(play).toHaveBeenCalledOnce();
  vi.spyOn(audio, 'paused', 'get').mockReturnValue(false);
  fireEvent.play(audio);
  expect(screen.getByRole('button', { name: 'Pause saung-gauk audio' })).toBeEnabled();
  fireEvent.change(screen.getByRole('slider'), { target: { value: '4.5' } });
  expect(audio.currentTime).toBe(4.5);
  fireEvent.click(screen.getByRole('button', { name: /Watch a 10-second/ }));
  expect(pause).toHaveBeenCalledOnce();
  const dialog = await screen.findByRole('dialog');
  const video = dialog.querySelector('video')!;
  fireEvent.loadedMetadata(video);
  expect(video.currentTime).toBe(4.5);
});

it('rejects a non-video drop locally and allows another selection after an upload error', async () => {
  const request = vi.fn().mockRejectedValue(new TypeError('Failed to fetch'));
  renderAnalyzer(request);
  const input = await screen.findByLabelText('Choose video');
  fireEvent.drop(input, { dataTransfer: { files: [new File(['test'], 'notes.txt', { type: 'text/plain' })] } });
  expect(screen.getByRole('alert')).toHaveTextContent('Choose a video file');
  expect(request).not.toHaveBeenCalled();

  fireEvent.change(input, { target: { files: [new File(['test'], 'harp.mp4', { type: 'video/mp4' })] } });
  expect(await screen.findByRole('alert')).toHaveTextContent('Could not reach the analysis server');
  expect(screen.getByLabelText('Choose video')).toBeEnabled();
});

it('tracks a queued upload, shows the result and can start another analysis', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ status: 'queued', job_id: 'job-1', file_name: 'harp.mp4' }))
    .mockResolvedValueOnce(Response.json({
      status: 'complete',
      job_id: 'job-1',
      result: {
        predicted_video_url: '/predictions/harp.mp4',
        right_av_alternating_on_off_slots: { sequence: [{ on_beat: { strings: [7], beat_index: 1 } }] },
      },
    }));
  vi.spyOn(window, 'scrollTo').mockImplementation(() => undefined);
  renderAnalyzer(request);
  const file = new File(['test'], 'harp.mp4', { type: 'video/mp4' });
  fireEvent.change(await screen.findByLabelText('Choose video'), { target: { files: [file] } });
  expect(screen.getByRole('status')).toHaveTextContent('Uploading video');
  expect(await screen.findByRole('heading', { name: 'Performance analysis' })).toBeVisible();
  expect(request).toHaveBeenNthCalledWith(1, expect.stringContaining('/api/jobs/predict-video'), expect.objectContaining({ body: file }));
  expect(request).toHaveBeenNthCalledWith(2, expect.stringContaining('/api/jobs/job-1'));
  expect(screen.getByText('Pair 1')).toBeVisible();
  expect(localStorage.getItem('myanmar-harp-active-prediction-job')).toBeNull();

  fireEvent.click(screen.getByRole('button', { name: 'Analyze another video' }));
  expect(screen.getByLabelText('Choose video')).toBeEnabled();
  expect(screen.queryByText('Pair 1')).not.toBeInTheDocument();
});

it('requests a short dataset clip without uploading the recording and displays frame progress', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ status: 'queued', job_id: 'clip' }))
    .mockResolvedValueOnce(Response.json({
      status: 'processing', job_id: 'clip', stage: 'running_prediction', frames_processed: 50, frames_total: 300,
    }));
  renderAnalyzer(request, datasetVideos);
  expect(await screen.findByRole('radio', { name: /practice.mov/ })).toBeChecked();
  fireEvent.change(screen.getByRole('slider'), { target: { value: '3' } });
  fireEvent.click(screen.getByRole('button', { name: 'Analyze video' }));
  const query = new URL(request.mock.calls[0][0], location.href).searchParams;
  expect(query.get('dataset_id')).toBe('short');
  expect(query.get('start_sec')).toBe('3');
  expect(query.get('clip_seconds')).toBe('5');
  expect(request.mock.calls[0][1]).toEqual({ method: 'POST' });
  expect(await screen.findByRole('progressbar')).toHaveAttribute('value', '50');
  expect(screen.getByRole('status')).toHaveTextContent('practice.mov · 3–8 s');
});

it('switches between sources, submits a full recording and keeps its name on cached results', async () => {
  const request = vi.fn().mockResolvedValue(Response.json({
    status: 'complete', result: { predicted_video_url: '/predictions/example.mp4', frames_processed: 1200 },
  }));
  renderAnalyzer(request, datasetVideos);
  fireEvent.click(await screen.findByRole('button', { name: 'Upload video' }));
  expect(screen.getByLabelText('Choose video')).toBeEnabled();
  fireEvent.click(screen.getByRole('button', { name: /Dataset 2/ }));
  fireEvent.click(screen.getByRole('radio', { name: /recital.mp4/ }));
  fireEvent.click(screen.getByRole('radio', { name: 'Full recording' }));
  fireEvent.click(screen.getByRole('button', { name: 'Analyze video' }));
  const query = new URL(request.mock.calls[0][0], location.href).searchParams;
  expect(query.get('dataset_id')).toBe('long');
  expect(query.get('start_sec')).toBe('0');
  expect(query.has('clip_seconds')).toBe(false);
  expect(await screen.findByRole('heading', { name: 'Performance analysis' })).toBeVisible();
  expect(screen.getByText('recital.mp4')).toBeVisible();
});

it('warns when the model is missing before starting a job', async () => {
  const request = vi.fn();
  renderAnalyzer(request, datasetVideos, false);
  expect(await screen.findByRole('alert')).toHaveTextContent('trained harp model');
  expect(screen.queryByRole('button', { name: 'Analyze video' })).toBeNull();
  expect(request).not.toHaveBeenCalled();
});
