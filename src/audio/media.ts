import { spawn, type ChildProcess } from 'node:child_process';
import { EventEmitter } from 'node:events';
import { existsSync } from 'node:fs';
import { delimiter, join } from 'node:path';
import type { AudioFormat } from '../config/settings.ts';
import { createStreamingWavHeader } from '../core/wav.ts';
import { CAPTURE_FRAME_BYTES, CAPTURE_SAMPLE_RATE, FrameChunker } from './chunker.ts';

export { CAPTURE_FRAME_BYTES, CAPTURE_SAMPLE_RATE };

export interface TtsAudioStream {
  readonly format: AudioFormat;
  readonly sampleRate?: number;
  readonly channels?: number;
  readonly chunks: AsyncIterable<Uint8Array>;
}

export interface CaptureDiagnostics {
  readonly backend: 'pulse' | 'alsa' | 'avfoundation' | 'custom';
  readonly ffmpegAvailable: boolean;
  readonly ffplayAvailable: boolean;
  readonly warnings: readonly string[];
  readonly captureProbeOk?: boolean;
  readonly captureProbeBytes?: number;
}

export interface AudioMedia {
  readonly kind: 'ffmpeg' | 'fake';
  diagnose(options?: { readonly probeCapture?: boolean }): Promise<CaptureDiagnostics>;
  startCapture(): Promise<void>;
  stopCapture(): Promise<Uint8Array | null>;
  onCaptureFrame(listener: (pcm16Frame: Uint8Array) => void): () => void;
  playStream(stream: TtsAudioStream, signal?: AbortSignal): Promise<void>;
  clearPlayback(): void;
  onError(listener: (message: string) => void): () => void;
  close(): Promise<void>;
  killSync(): void;
}

export interface FfmpegMediaOptions {
  readonly captureCommand?: readonly string[] | null;
  readonly playbackCommand?: readonly string[] | null;
  readonly platform?: NodeJS.Platform;
  readonly env?: Readonly<Record<string, string | undefined>>;
  readonly captureStartupTimeoutMs?: number;
  readonly stopGraceMs?: number;
  readonly pulseFallbackWindowMs?: number;
}

export interface FakeMedia extends AudioMedia {
  readonly kind: 'fake';
  readonly captureActive: boolean;
  readonly playedStreams: { readonly format: AudioFormat; readonly sampleRate?: number; readonly bytes: Uint8Array }[];
  readonly clearPlaybackCount: number;
  readonly killSyncCount: number;
  emitFrame(frame: Uint8Array): void;
  emitError(message: string): void;
}

export function resolveCommandBinary(
  binary: string,
  env: Readonly<Record<string, string | undefined>> = process.env,
): string | undefined {
  if (!binary) return undefined;
  if (binary.includes('/') || binary.includes('\\')) {
    return existsSync(binary) ? binary : undefined;
  }
  const pathValue = env.PATH ?? '';
  for (const dir of pathValue.split(delimiter)) {
    if (!dir) continue;
    const candidate = join(dir, binary);
    if (existsSync(candidate)) return candidate;
  }
  return undefined;
}

export function defaultCaptureCommandForBackend(
  backend: 'pulse' | 'alsa' | 'avfoundation',
  sampleRate = CAPTURE_SAMPLE_RATE,
): readonly string[] {
  const inputDevice = backend === 'avfoundation' ? ':default' : 'default';
  return [
    'ffmpeg',
    '-hide_banner',
    '-loglevel',
    'error',
    '-f',
    backend,
    '-i',
    inputDevice,
    '-ac',
    '1',
    '-ar',
    String(sampleRate),
    '-f',
    's16le',
    'pipe:1',
  ];
}

export function defaultPlaybackCommand(): readonly string[] {
  return ['ffplay', '-nodisp', '-autoexit', '-nostats', '-loglevel', 'error', '-i', 'pipe:0'];
}

function hasPulseSocket(env: Readonly<Record<string, string | undefined>>): boolean {
  if (env.PULSE_SERVER && env.PULSE_SERVER.trim().length > 0) return true;
  const xdg = env.XDG_RUNTIME_DIR?.trim();
  if (xdg && existsSync(join(xdg, 'pulse', 'native'))) return true;
  if (typeof process.getuid === 'function') {
    const uid = process.getuid();
    if (existsSync(`/run/user/${String(uid)}/pulse/native`)) return true;
  }
  return false;
}

async function queryFfmpegDevices(
  ffmpegBin: string,
): Promise<{ readonly hasPulse: boolean; readonly hasAlsa: boolean }> {
  return new Promise((resolve) => {
    const child = spawn(ffmpegBin, ['-hide_banner', '-devices'], {
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    let output = '';
    child.stdout?.on('data', (d: Buffer) => {
      output += d.toString('utf8');
    });
    child.stderr?.on('data', (d: Buffer) => {
      output += d.toString('utf8');
    });
    const timer = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch {
        /* ignore */
      }
      resolve({ hasPulse: false, hasAlsa: true });
    }, 3000);
    child.once('error', () => {
      clearTimeout(timer);
      resolve({ hasPulse: false, hasAlsa: true });
    });
    child.once('close', () => {
      clearTimeout(timer);
      const hasPulse = /^\s*D[E\s]+pulse\b/m.test(output);
      const hasAlsa = /^\s*D[E\s]+alsa\b/m.test(output);
      resolve({ hasPulse, hasAlsa });
    });
  });
}

async function writeChunkWithBackpressure(
  stdin: NodeJS.WritableStream,
  chunk: Uint8Array,
  signal?: AbortSignal,
): Promise<void> {
  if (signal?.aborted) return;
  if (!stdin.write(chunk)) {
    await new Promise<void>((resolve, reject) => {
      const cleanup = () => {
        stdin.off('drain', onDrain);
        stdin.off('error', onError);
        stdin.off('close', onClose);
        signal?.removeEventListener('abort', onAbort);
      };
      const onDrain = () => {
        cleanup();
        resolve();
      };
      const onClose = () => {
        cleanup();
        resolve();
      };
      const onAbort = () => {
        cleanup();
        resolve();
      };
      const onError = (err: Error) => {
        cleanup();
        if ((err as NodeJS.ErrnoException).code === 'EPIPE') {
          resolve();
          return;
        }
        reject(err);
      };
      stdin.once('drain', onDrain);
      stdin.once('close', onClose);
      stdin.once('error', onError);
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }
}

export function createFfmpegMedia(options: FfmpegMediaOptions = {}): AudioMedia {
  const platform = options.platform ?? process.platform;
  const env = options.env ?? process.env;
  const captureStartupTimeoutMs = options.captureStartupTimeoutMs ?? 5_000;
  const stopGraceMs = options.stopGraceMs ?? 1_000;
  const pulseFallbackWindowMs = options.pulseFallbackWindowMs ?? 500;

  const events = new EventEmitter();
  const activeChildren = new Set<ChildProcess>();

  interface CaptureSession {
    readonly child: ChildProcess;
    readonly chunker: FrameChunker;
    readonly tailFrames: Uint8Array[];
    stopping: boolean;
  }

  let cachedBackend: 'pulse' | 'alsa' | 'avfoundation' | 'custom' | null =
    options.captureCommand && options.captureCommand.length > 0 ? 'custom' : null;
  let activeCapture: CaptureSession | null = null;
  let startingCapture: CaptureSession | null = null;
  let pendingCaptureStart: Promise<void> | null = null;
  let pendingCaptureStop: Promise<Uint8Array | null> | null = null;
  let captureGeneration = 0;
  let stopSeq = 0;
  let playbackChild: ChildProcess | null = null;
  let playbackAborted = false;
  let closed = false;

  async function resolveBackend(): Promise<'pulse' | 'alsa' | 'avfoundation' | 'custom'> {
    if (cachedBackend) return cachedBackend;
    if (platform === 'darwin') {
      cachedBackend = 'avfoundation';
      return cachedBackend;
    }
    const ffmpegBin = resolveCommandBinary('ffmpeg', env);
    if (!ffmpegBin) {
      cachedBackend = 'alsa';
      return cachedBackend;
    }
    const devices = await queryFfmpegDevices(ffmpegBin);
    if (devices.hasPulse && hasPulseSocket(env)) {
      cachedBackend = 'pulse';
    } else {
      cachedBackend = 'alsa';
    }
    return cachedBackend;
  }

  function buildCaptureCommand(backend: 'pulse' | 'alsa' | 'avfoundation' | 'custom'): readonly string[] {
    if (backend === 'custom' && options.captureCommand && options.captureCommand.length > 0) {
      return options.captureCommand;
    }
    const effective = backend === 'custom' ? (platform === 'darwin' ? 'avfoundation' : 'alsa') : backend;
    return defaultCaptureCommandForBackend(effective, CAPTURE_SAMPLE_RATE);
  }

  function buildPlaybackCommand(): readonly string[] {
    if (options.playbackCommand && options.playbackCommand.length > 0) {
      return options.playbackCommand;
    }
    return defaultPlaybackCommand();
  }

  function stopCaptureSession(session: CaptureSession): Promise<Uint8Array | null> {
    session.stopping = true;
    const { child, chunker } = session;

    const stdoutEnded = new Promise<void>((resolve) => {
      if (
        !child.stdout ||
        child.stdout.readableEnded ||
        child.stdout.destroyed ||
        child.stdout.closed
      ) {
        resolve();
        return;
      }
      const done = () => {
        child.stdout?.off('end', done);
        child.stdout?.off('close', done);
        child.stdout?.off('error', done);
        resolve();
      };
      child.stdout.once('end', done);
      child.stdout.once('close', done);
      child.stdout.once('error', done);
    });

    const childClosed = new Promise<void>((resolve) => {
      if (child.exitCode !== null || child.signalCode !== null) {
        resolve();
        return;
      }
      const done = () => {
        child.off('close', done);
        child.off('error', done);
        resolve();
      };
      child.once('close', done);
      child.once('error', done);
    });

    try {
      child.kill('SIGINT');
    } catch {
      /* already exited */
    }

    const termTimer = setTimeout(() => {
      try {
        if (child.exitCode === null && child.signalCode === null) {
          child.kill('SIGTERM');
        }
      } catch {
        /* ignore */
      }
    }, stopGraceMs);
    termTimer.unref?.();

    const killTimer = setTimeout(() => {
      try {
        if (child.exitCode === null && child.signalCode === null) {
          child.kill('SIGKILL');
        }
      } catch {
        /* ignore */
      }
    }, stopGraceMs + 500);
    killTimer.unref?.();

    let safetyTimer: ReturnType<typeof setTimeout> | null = null;
    const safetyPromise = new Promise<void>((resolve) => {
      safetyTimer = setTimeout(() => {
        try {
          child.stdout?.destroy();
        } catch {
          /* ignore */
        }
        try {
          if (child.exitCode === null && child.signalCode === null) {
            child.kill('SIGKILL');
          }
        } catch {
          /* ignore */
        }
        resolve();
      }, stopGraceMs + 1_500);
      safetyTimer.unref?.();
    });

    return Promise.race([Promise.all([stdoutEnded, childClosed]).then(() => undefined), safetyPromise]).then(() => {
      clearTimeout(termTimer);
      clearTimeout(killTimer);
      if (safetyTimer) clearTimeout(safetyTimer);
      activeChildren.delete(child);
      if (activeCapture === session) activeCapture = null;
      if (startingCapture === session) startingCapture = null;
      const finalRemainder = chunker.flush();
      if (finalRemainder && finalRemainder.byteLength > 0) {
        session.tailFrames.push(finalRemainder);
      }
      if (session.tailFrames.length === 0) return null;
      return session.tailFrames.length === 1
        ? session.tailFrames[0]!
        : Buffer.concat(session.tailFrames);
    });
  }

  function spawnCaptureOnce(
    command: readonly string[],
    myGen: number,
  ): Promise<{ readonly session: CaptureSession; readonly firstFrameMs: number } | null> {
    return new Promise((resolve, reject) => {
      if (closed || myGen !== captureGeneration) {
        resolve(null);
        return;
      }
      const [bin, ...args] = command;
      if (!bin) {
        reject(new Error('Capture command is empty.'));
        return;
      }
      const resolved = resolveCommandBinary(bin, env);
      if (!resolved) {
        reject(new Error(`Audio capture binary "${bin}" was not found on PATH.`));
        return;
      }

      const child = spawn(resolved, args, {
        stdio: ['ignore', 'pipe', 'pipe'],
        env: env as NodeJS.ProcessEnv,
      });
      const session: CaptureSession = {
        child,
        chunker: new FrameChunker(CAPTURE_FRAME_BYTES),
        tailFrames: [],
        stopping: false,
      };
      activeChildren.add(child);
      startingCapture = session;

      const startedAt = Date.now();
      let gotFirstFrame = false;
      let settled = false;
      let stderrBuf = '';

      const startupTimer = setTimeout(() => {
        if (settled) return;
        settled = true;
        session.stopping = true;
        if (startingCapture === session) startingCapture = null;
        try {
          child.kill('SIGKILL');
        } catch {
          /* ignore */
        }
        activeChildren.delete(child);
        reject(
          new Error(
            `Audio capture timed out waiting for first PCM frame (${String(captureStartupTimeoutMs)}ms)${stderrBuf ? `: ${stderrBuf.trim()}` : ''}`,
          ),
        );
      }, captureStartupTimeoutMs);

      child.stderr?.on('data', (chunk: Buffer) => {
        stderrBuf += chunk.toString('utf8');
        if (stderrBuf.length > 4096) stderrBuf = stderrBuf.slice(-4096);
      });

      child.stdout?.on('data', (chunk: Buffer) => {
        if (!gotFirstFrame && chunk.byteLength > 0) {
          gotFirstFrame = true;
          if (!settled) {
            settled = true;
            clearTimeout(startupTimer);
            if (startingCapture === session) startingCapture = null;
            resolve({ session, firstFrameMs: Date.now() - startedAt });
          }
        }
        if (session.stopping) {
          // Preserve buffered pipe bytes & SIGINT-flushed tail frames without emitting live capture events
          session.chunker.push(chunk, (frame) => {
            session.tailFrames.push(frame);
          });
          return;
        }
        session.chunker.push(chunk, (frame) => {
          events.emit('capture', frame);
        });
      });

      child.once('error', (err) => {
        activeChildren.delete(child);
        if (activeCapture === session) activeCapture = null;
        if (startingCapture === session) startingCapture = null;
        if (!settled) {
          settled = true;
          clearTimeout(startupTimer);
          if (session.stopping || myGen !== captureGeneration || closed) {
            resolve(null);
            return;
          }
          reject(err);
          return;
        }
        if (!session.stopping && !closed) {
          events.emit('error', `Audio capture error: ${err.message}`);
        }
      });

      child.once('close', (code, exitSignal) => {
        activeChildren.delete(child);
        if (activeCapture === session) activeCapture = null;
        if (startingCapture === session) startingCapture = null;
        const elapsed = Date.now() - startedAt;
        if (!settled) {
          settled = true;
          clearTimeout(startupTimer);
          if (session.stopping || myGen !== captureGeneration || closed) {
            resolve(null);
            return;
          }
          const detail = stderrBuf.trim() || (exitSignal ? `signal ${exitSignal}` : `exit code ${String(code)}`);
          const err = new Error(`Audio capture exited before producing audio (${String(elapsed)}ms): ${detail}`);
          (err as Error & { earlyExitMs?: number }).earlyExitMs = elapsed;
          reject(err);
          return;
        }
        if (!session.stopping && !closed) {
          const reason = exitSignal ? `signal ${exitSignal}` : `exit code ${String(code)}`;
          const detail = stderrBuf.trim();
          events.emit(
            'error',
            `Audio capture exited unexpectedly (${reason})${detail ? `: ${detail}` : ''}`,
          );
        }
      });
    });
  }

  async function startCapture(): Promise<void> {
    const entryStopSeq = stopSeq;
    while (true) {
      if (closed) throw new Error('AudioMedia is closed.');
      if (activeCapture) return;
      if (pendingCaptureStart) {
        await pendingCaptureStart;
        if (closed) throw new Error('AudioMedia is closed.');
        if (activeCapture) return;
        if (stopSeq !== entryStopSeq) return;
        // Previous pending start was invalidated before our call entered; start a fresh capture.
        continue;
      }

      const myGen = ++captureGeneration;
      const startTask = (async () => {
        if (pendingCaptureStop) {
          await pendingCaptureStop.catch(() => null);
        }
        if (closed) throw new Error('AudioMedia is closed.');
        if (myGen !== captureGeneration || activeCapture) return;

        const backend = await resolveBackend();
        if (closed || myGen !== captureGeneration) return;
        const command = buildCaptureCommand(backend);

        let started: { readonly session: CaptureSession; readonly firstFrameMs: number } | null;
        try {
          started = await spawnCaptureOnce(command, myGen);
        } catch (err) {
          if (closed || myGen !== captureGeneration) return;
          // Linux first-capture fallback: if pulse exits non-zero within 500ms before first frame, retry ALSA and cache.
          const earlyExitMs = (err as { earlyExitMs?: number } | undefined)?.earlyExitMs;
          if (
            platform === 'linux' &&
            backend === 'pulse' &&
            earlyExitMs !== undefined &&
            earlyExitMs <= pulseFallbackWindowMs
          ) {
            cachedBackend = 'alsa';
            const alsaCommand = buildCaptureCommand('alsa');
            started = await spawnCaptureOnce(alsaCommand, myGen);
          } else {
            throw err;
          }
        }

        if (!started) return;
        if (closed || myGen !== captureGeneration || started.session.stopping) {
          await stopCaptureSession(started.session);
          return;
        }
        activeCapture = started.session;
      })();

      const wrappedStart: Promise<void> = startTask.finally(() => {
        if (pendingCaptureStart === wrappedStart) pendingCaptureStart = null;
      });
      pendingCaptureStart = wrappedStart;
      await wrappedStart;
      if (closed) throw new Error('AudioMedia is closed.');
      if (activeCapture || stopSeq !== entryStopSeq) return;
    }
  }

  async function stopCapture(): Promise<Uint8Array | null> {
    captureGeneration += 1;
    stopSeq += 1;

    // If a capture child is still starting up, escalate stop signals via stopCaptureSession
    let inflightStop: Promise<Uint8Array | null> | null = null;
    if (startingCapture) {
      const inflight = startingCapture;
      startingCapture = null;
      inflightStop = stopCaptureSession(inflight);
    }

    if (pendingCaptureStart) {
      await pendingCaptureStart.catch(() => {});
    }

    if (inflightStop) {
      const tail = await inflightStop.catch(() => null);
      if (!activeCapture) return tail;
    }

    if (pendingCaptureStop) {
      return pendingCaptureStop;
    }

    const session = activeCapture;
    activeCapture = null;
    if (!session) {
      return null;
    }

    const wrappedStop: Promise<Uint8Array | null> = stopCaptureSession(session).finally(() => {
      if (pendingCaptureStop === wrappedStop) pendingCaptureStop = null;
    });
    pendingCaptureStop = wrappedStop;
    return wrappedStop;
  }

  function clearPlayback(): void {
    playbackAborted = true;
    const child = playbackChild;
    playbackChild = null;
    if (!child) return;
    try {
      child.stdin?.destroy();
    } catch {
      /* ignore */
    }
    try {
      child.kill('SIGTERM');
    } catch {
      /* ignore */
    }
    const timer = setTimeout(() => {
      try {
        if (child.exitCode === null && child.signalCode === null) {
          child.kill('SIGKILL');
        }
      } catch {
        /* ignore */
      }
    }, 300);
    timer.unref?.();
  }

  async function playStream(stream: TtsAudioStream, signal?: AbortSignal): Promise<void> {
    if (closed || signal?.aborted) return;
    clearPlayback();
    playbackAborted = false;

    const command = buildPlaybackCommand();
    const [bin, ...args] = command;
    if (!bin) throw new Error('Playback command is empty.');
    const resolved = resolveCommandBinary(bin, env);
    if (!resolved) {
      throw new Error(
        `Audio playback binary "${bin}" was not found on PATH. Install ffmpeg/ffplay or configure audio.playbackCommand (e.g. afplay / paplay / mpv).`,
      );
    }

    const child = spawn(resolved, args, {
      stdio: ['pipe', 'ignore', 'pipe'],
      env: env as NodeJS.ProcessEnv,
    });
    activeChildren.add(child);
    playbackChild = child;

    let stderrBuf = '';
    child.stderr?.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf8');
      if (stderrBuf.length > 4096) stderrBuf = stderrBuf.slice(-4096);
    });
    child.stdin?.on('error', () => {
      // EPIPE handled on close/abort
    });

    const onAbort = () => {
      if (playbackChild === child) {
        clearPlayback();
      } else {
        try {
          child.kill('SIGTERM');
        } catch {
          /* ignore */
        }
      }
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    const childClosed = new Promise<{ readonly code: number | null; readonly signal: NodeJS.Signals | null }>(
      (resolve, reject) => {
        child.once('error', (err) => {
          activeChildren.delete(child);
          if (playbackChild === child) playbackChild = null;
          reject(err);
        });
        child.once('close', (code, exitSignal) => {
          activeChildren.delete(child);
          if (playbackChild === child) playbackChild = null;
          resolve({ code, signal: exitSignal });
        });
      },
    );
    // Prevent unhandled promise rejection if playStream exits early via exception before awaiting childClosed
    childClosed.catch(() => {});

    const terminateChild = () => {
      if (playbackChild === child) {
        clearPlayback();
        return;
      }
      try {
        child.stdin?.destroy();
      } catch {
        /* ignore */
      }
      try {
        if (child.exitCode === null && child.signalCode === null) {
          child.kill('SIGTERM');
        }
      } catch {
        /* ignore */
      }
      const timer = setTimeout(() => {
        try {
          if (child.exitCode === null && child.signalCode === null) {
            child.kill('SIGKILL');
          }
        } catch {
          /* ignore */
        }
      }, 300);
      timer.unref?.();
    };

    try {
      const stdin = child.stdin;
      if (!stdin) throw new Error('Playback process stdin is unavailable.');

      if (stream.format === 'pcm') {
        const header = createStreamingWavHeader(stream.sampleRate ?? 24_000, stream.channels ?? 1);
        await writeChunkWithBackpressure(stdin, header, signal);
      }

      for await (const chunk of stream.chunks) {
        if (closed || playbackAborted || signal?.aborted || child.exitCode !== null) break;
        if (chunk.byteLength === 0) continue;
        await writeChunkWithBackpressure(stdin, chunk, signal);
      }

      if (!stdin.destroyed && !stdin.writableEnded) {
        stdin.end();
      }

      const result = await childClosed;
      if (playbackAborted || signal?.aborted || closed) return;

      const trimmedStderr = stderrBuf.trim();
      const fatalStderr = /audio open failed|Failed to open|Invalid data found/i.test(trimmedStderr);
      if (result.code !== 0 || fatalStderr) {
        throw new Error(
          `Audio playback failed (code=${String(result.code)}): ${trimmedStderr || 'unknown ffplay error'}`,
        );
      }
    } catch (err) {
      terminateChild();
      throw err;
    } finally {
      signal?.removeEventListener('abort', onAbort);
    }
  }

  async function diagnose(diagOptions?: { readonly probeCapture?: boolean }): Promise<CaptureDiagnostics> {
    const warnings: string[] = [];
    const customCaptureBin = options.captureCommand?.[0];
    const customPlaybackBin = options.playbackCommand?.[0];

    const ffmpegAvailable = Boolean(resolveCommandBinary(customCaptureBin ?? 'ffmpeg', env));
    const ffplayAvailable = Boolean(resolveCommandBinary(customPlaybackBin ?? 'ffplay', env));
    const backend = await resolveBackend();

    if (!ffmpegAvailable) {
      const hint = platform === 'darwin' ? 'brew install ffmpeg' : 'sudo apt install ffmpeg';
      warnings.push(`Missing capture binary "${customCaptureBin ?? 'ffmpeg'}". Install via: ${hint}`);
    }
    if (!ffplayAvailable) {
      warnings.push(
        `Missing playback binary "${customPlaybackBin ?? 'ffplay'}". Install full ffmpeg with ffplay or set audio.playbackCommand (e.g. afplay / paplay / mpv).`,
      );
    }
    if (env.SSH_CONNECTION || env.SSH_TTY) {
      warnings.push(
        'Detected SSH remote session: audio capture and playback run on the remote host, not your local machine.',
      );
    }
    if (platform === 'darwin') {
      warnings.push(
        'On macOS, grant Microphone permission (TCC) to your terminal app (System Settings → Privacy & Security → Microphone).',
      );
    }

    if (!diagOptions?.probeCapture || !ffmpegAvailable) {
      return { backend, ffmpegAvailable, ffplayAvailable, warnings };
    }

    // 350ms test capture probe for /voice doctor
    let probeBytes = 0;
    const unsub = onCaptureFrame((frame) => {
      probeBytes += frame.byteLength;
    });
    try {
      await startCapture();
      await new Promise((resolve) => setTimeout(resolve, 350));
      const tail = await stopCapture();
      if (tail) probeBytes += tail.byteLength;
      return {
        backend: cachedBackend ?? backend,
        ffmpegAvailable,
        ffplayAvailable,
        warnings,
        captureProbeOk: probeBytes > 0,
        captureProbeBytes: probeBytes,
      };
    } catch (err) {
      warnings.push(`Capture probe failed: ${err instanceof Error ? err.message : String(err)}`);
      return {
        backend: cachedBackend ?? backend,
        ffmpegAvailable,
        ffplayAvailable,
        warnings,
        captureProbeOk: false,
        captureProbeBytes: probeBytes,
      };
    } finally {
      unsub();
    }
  }

  function onCaptureFrame(listener: (pcm16Frame: Uint8Array) => void): () => void {
    events.on('capture', listener);
    return () => {
      events.off('capture', listener);
    };
  }

  function onError(listener: (message: string) => void): () => void {
    events.on('error', listener);
    return () => {
      events.off('error', listener);
    };
  }

  function killSync(): void {
    captureGeneration += 1;
    stopSeq += 1;
    for (const child of activeChildren) {
      try {
        child.kill('SIGKILL');
      } catch {
        /* ignore */
      }
    }
    activeChildren.clear();
    activeCapture = null;
    startingCapture = null;
    playbackChild = null;
  }

  async function close(): Promise<void> {
    closed = true;
    clearPlayback();
    await stopCapture();
    killSync();
    events.removeAllListeners();
  }

  return {
    kind: 'ffmpeg',
    diagnose,
    startCapture,
    stopCapture,
    onCaptureFrame,
    playStream,
    clearPlayback,
    onError,
    close,
    killSync,
  };
}

export function createFakeMedia(options?: {
  readonly playDelayMs?: number;
  readonly failPlayWith?: Error;
}): FakeMedia {
  const events = new EventEmitter();
  const playedStreams: { readonly format: AudioFormat; readonly sampleRate?: number; readonly bytes: Uint8Array }[] = [];
  let captureActive = false;
  let clearPlaybackCount = 0;
  let killSyncCount = 0;
  let currentPlayAbort: (() => void) | null = null;

  return {
    kind: 'fake',
    get captureActive() {
      return captureActive;
    },
    playedStreams,
    get clearPlaybackCount() {
      return clearPlaybackCount;
    },
    get killSyncCount() {
      return killSyncCount;
    },
    async diagnose(diagOptions) {
      if (diagOptions?.probeCapture === false) {
        return {
          backend: 'custom',
          ffmpegAvailable: true,
          ffplayAvailable: true,
          warnings: [],
        };
      }
      return {
        backend: 'custom',
        ffmpegAvailable: true,
        ffplayAvailable: true,
        warnings: [],
        captureProbeOk: true,
        captureProbeBytes: 1024,
      };
    },
    async startCapture() {
      captureActive = true;
    },
    async stopCapture() {
      captureActive = false;
      return null;
    },
    onCaptureFrame(listener) {
      events.on('capture', listener);
      return () => {
        events.off('capture', listener);
      };
    },
    emitFrame(frame) {
      if (captureActive) events.emit('capture', frame);
    },
    emitError(message) {
      events.emit('error', message);
    },
    async playStream(stream, signal) {
      if (options?.failPlayWith) throw options.failPlayWith;
      const chunks: Buffer[] = [];
      let interrupted = false;

      const onAbort = () => {
        interrupted = true;
      };
      currentPlayAbort = onAbort;
      signal?.addEventListener('abort', onAbort, { once: true });

      try {
        for await (const chunk of stream.chunks) {
          if (interrupted || signal?.aborted) break;
          chunks.push(Buffer.from(chunk));
          if (options?.playDelayMs) {
            await new Promise((resolve) => setTimeout(resolve, options.playDelayMs));
          }
        }
        if (!interrupted && !signal?.aborted) {
          const entry: { format: AudioFormat; sampleRate?: number; bytes: Uint8Array } = {
            format: stream.format,
            bytes: Buffer.concat(chunks),
          };
          if (stream.sampleRate !== undefined) entry.sampleRate = stream.sampleRate;
          playedStreams.push(entry);
        }
      } finally {
        signal?.removeEventListener('abort', onAbort);
        if (currentPlayAbort === onAbort) currentPlayAbort = null;
      }
    },
    clearPlayback() {
      clearPlaybackCount += 1;
      currentPlayAbort?.();
    },
    onError(listener) {
      events.on('error', listener);
      return () => {
        events.off('error', listener);
      };
    },
    async close() {
      captureActive = false;
      currentPlayAbort?.();
      events.removeAllListeners();
    },
    killSync() {
      killSyncCount += 1;
      captureActive = false;
      currentPlayAbort?.();
    },
  };
}
