import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, expect, it, vi } from 'vitest';
import Home from '@/pages/Home';
import Analyzer from '@/pages/Index';
import GlassSignal from '@/components/GlassSignal';

const routerOptions = { v7_relativeSplatPath: true, v7_startTransition: true };

function renderAnalyzer(request: ReturnType<typeof vi.fn>) {
  vi.stubGlobal('fetch', request);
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

it('pauses the glass waveform offscreen and respects motion changes during an upload', () => {
  let setVisible: (visible: boolean) => void;
  const disconnect = vi.fn();
  vi.stubGlobal('IntersectionObserver', class {
    constructor(callback: (entries: Partial<IntersectionObserverEntry>[]) => void) {
      setVisible = isIntersecting => callback([{ isIntersecting }]);
    }
    observe() {}
    disconnect = disconnect;
  });
  const preference = Object.assign(new EventTarget(), { matches: false });
  vi.spyOn(window, 'matchMedia').mockReturnValue(preference as MediaQueryList);
  const frame = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(24);
  const cancel = vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => {});
  const { container, unmount, rerender } = render(<div><GlassSignal /></div>);
  const signal = container.querySelector('.glass-signal')!;
  expect(signal).toHaveAttribute('aria-hidden', 'true');
  expect(signal.querySelectorAll('.signal-strings path[d]')).toHaveLength(17);
  expect(frame).not.toHaveBeenCalled();
  setVisible(true);
  expect(frame).toHaveBeenCalledOnce();
  setVisible(false);
  expect(cancel).toHaveBeenCalledWith(24);
  expect(signal).not.toHaveAttribute('data-playing');
  setVisible(true);
  rerender(<div><GlassSignal signal="uploading" /></div>);
  expect(signal).toHaveAttribute('data-surge');
  preference.matches = true;
  preference.dispatchEvent(new Event('change'));
  expect(signal).not.toHaveAttribute('data-playing');
  expect(signal).not.toHaveAttribute('data-surge');
  expect(frame).toHaveBeenCalledTimes(2);
  unmount();
  expect(disconnect).toHaveBeenCalledOnce();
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

it('shows the uploader immediately without a source toggle or recording lookup', () => {
  const request = vi.fn();
  renderAnalyzer(request);
  expect(screen.getByLabelText('Choose video')).toBeEnabled();
  expect(screen.queryByRole('group', { name: 'Video source' })).not.toBeInTheDocument();
  expect(screen.queryByText(/dataset/i)).not.toBeInTheDocument();
  expect(request).not.toHaveBeenCalled();
});

it('uploads a dropped video and displays frame progress', async () => {
  const request = vi.fn()
    .mockResolvedValueOnce(Response.json({ status: 'queued', job_id: 'clip' }))
    .mockResolvedValueOnce(Response.json({
      status: 'processing', job_id: 'clip', stage: 'running_prediction', frames_processed: 50, frames_total: 300,
    }));
  renderAnalyzer(request);
  const video = new File(['performance'], 'practice.mov', { type: 'video/quicktime' });
  fireEvent.drop(screen.getByLabelText('Choose video'), { dataTransfer: { files: [video] } });
  const [url, options] = request.mock.calls[0];
  expect(url).toContain('/api/jobs/predict-video');
  expect(url).not.toMatch(/dataset_id|start_sec|clip_seconds/);
  expect(options).toEqual({
    method: 'POST',
    headers: { 'Content-Type': 'video/quicktime', 'X-File-Name': 'practice.mov' },
    body: video,
  });
  expect(await screen.findByRole('progressbar')).toHaveAttribute('value', '50');
  expect(screen.getByRole('status')).toHaveTextContent('practice.mov');
});

it.each([
  ['သီချင်း.mov', 'upload.mov'],
  ['recital\npart1.mov', 'upload.mov'],
])('keeps %j for display while sending a safe upload header', async (name, header) => {
  const request = vi.fn().mockResolvedValue(Response.json({
    status: 'complete', file_name: header, result: { predicted_video_url: '/predictions/example.mp4' },
  }));
  renderAnalyzer(request);
  const file = new File(['performance'], name, { type: 'video/quicktime' });
  fireEvent.change(screen.getByLabelText('Choose video'), { target: { files: [file] } });
  expect(await screen.findByRole('heading', { name: 'Performance analysis' })).toBeVisible();
  expect(request.mock.calls[0][1].headers['X-File-Name']).toBe(header);
  expect(screen.getByText(name, { normalizer: text => text })).toBeVisible();
});

it('shows cached results with the uploaded file name without polling', async () => {
  const request = vi.fn().mockResolvedValue(Response.json({
    status: 'complete', stage: 'cache_hit', file_name: 'cached.mp4',
    result: { predicted_video_url: '/predictions/example.mp4', frames_processed: 1200 },
  }));
  renderAnalyzer(request);
  const video = new File(['performance'], 'recital.mp4', { type: 'video/mp4' });
  fireEvent.change(screen.getByLabelText('Choose video'), { target: { files: [video] } });
  expect(await screen.findByRole('heading', { name: 'Performance analysis' })).toBeVisible();
  expect(screen.getByText('recital.mp4')).toBeVisible();
  expect(request).toHaveBeenCalledOnce();
});

it('explains a missing model without displaying the server file path and allows a retry', async () => {
  const request = vi.fn().mockResolvedValue(Response.json(
    { detail: 'Model not found: /server/weights/best.pt' }, { status: 500 },
  ));
  renderAnalyzer(request);
  fireEvent.change(screen.getByLabelText('Choose video'), {
    target: { files: [new File(['performance'], 'recital.mp4', { type: 'video/mp4' })] },
  });
  expect(await screen.findByRole('alert')).toHaveTextContent('trained harp model');
  expect(screen.getByRole('alert')).not.toHaveTextContent('/server/weights');
  expect(screen.getByLabelText('Choose video')).toBeEnabled();
});
