import { existsSync } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

export interface LoadedEnvResult {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly path: string;
  readonly loadedPaths: readonly string[];
  readonly loaded: boolean;
  readonly loadedKeys: readonly string[];
  readonly warnings: readonly string[];
}

export const ENV_TEMPLATE = `# Pi Voice Bridge local environment variables (keep permissions 0600)
# Shell-exported variables always take precedence over values in this file.

# OpenRouter (used for Summarizer / TTS or Cloud ASR)
OPENROUTER_API_KEY=

# Alibaba Cloud Qwen Token Plan (sk-sp-...)
QWEN_TOKEN_PLAN_API_KEY=
QWEN_TOKEN_PLAN_BASE_URL=https://token-plan.maas.qianwenaiapi.com

# Alibaba Cloud DashScope standard pay-as-you-go (sk-...)
DASHSCOPE_API_KEY=

# Local sherpa-onnx ASR server (default: http://127.0.0.1:8787/v1)
# LOCAL_ASR_BASE_URL=http://127.0.0.1:8787/v1
`;

export function resolveEnvFilePath(
  env: Readonly<Record<string, string | undefined>> = process.env,
): string {
  const xdg = env.XDG_CONFIG_HOME?.trim();
  const base = xdg && xdg.length > 0 ? xdg : join(homedir(), '.config');
  return join(base, 'pi-voice-bridge', '.env');
}

export function resolvePackageEnvFilePath(): string | undefined {
  let current = dirname(fileURLToPath(import.meta.url));
  for (let depth = 0; depth < 6; depth += 1) {
    if (existsSync(join(current, 'package.json'))) {
      return join(current, '.env');
    }
    const parent = dirname(current);
    if (parent === current) break;
    current = parent;
  }
  return undefined;
}

function stripInlineComment(raw: string): string {
  const hashIndex = raw.indexOf(' #');
  return hashIndex >= 0 ? raw.slice(0, hashIndex).trim() : raw.trim();
}

export function parseDotEnv(content: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const rawLine of content.split(/\r?\n/)) {
    let line = rawLine.replace(/^\uFEFF/, '').trim();
    if (!line || line.startsWith('#')) continue;
    if (line.startsWith('export ')) {
      line = line.slice('export '.length).trim();
    }
    const eq = line.indexOf('=');
    if (eq <= 0) continue;

    const key = line.slice(0, eq).trim();
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue;

    let value = line.slice(eq + 1).trim();
    if (
      (value.startsWith('"') && value.endsWith('"') && value.length >= 2) ||
      (value.startsWith("'") && value.endsWith("'") && value.length >= 2)
    ) {
      value = value.slice(1, -1);
    } else {
      value = stripInlineComment(value);
    }

    if (value.length > 0) {
      result[key] = value;
    }
  }
  return result;
}

/**
 * Loads `.env` files underneath `baseEnv` without mutating `process.env`.
 * Precedence: shell `baseEnv` > `~/.config/pi-voice-bridge/.env` > `<package-root>/.env`.
 * When `envFilePath` is explicitly passed, only that single file (or list of files) is checked.
 */
export async function loadMergedEnv(
  baseEnv: Readonly<Record<string, string | undefined>> = process.env,
  envFilePath?: string | readonly string[],
): Promise<LoadedEnvResult> {
  const primaryPath = resolveEnvFilePath(baseEnv);
  const candidatePaths: string[] = [];

  if (typeof envFilePath === 'string') {
    candidatePaths.push(envFilePath);
  } else if (Array.isArray(envFilePath)) {
    candidatePaths.push(...envFilePath);
  } else {
    candidatePaths.push(primaryPath);
    const pkgEnv = resolvePackageEnvFilePath();
    if (pkgEnv && pkgEnv !== primaryPath) {
      candidatePaths.push(pkgEnv);
    }
  }

  const warnings: string[] = [];
  const merged: Record<string, string | undefined> = { ...baseEnv };
  const loadedKeys: string[] = [];
  const loadedPaths: string[] = [];

  for (const filePath of candidatePaths) {
    let content: string;
    try {
      content = await readFile(filePath, 'utf8');
    } catch (err) {
      const code = (err as NodeJS.ErrnoException | undefined)?.code;
      if (code === 'ENOENT') continue;
      warnings.push(
        `Failed to read ${filePath}: ${err instanceof Error ? err.message : String(err)}`,
      );
      continue;
    }

    loadedPaths.push(filePath);

    if (process.platform !== 'win32') {
      try {
        const info = await stat(filePath);
        if ((info.mode & 0o077) !== 0) {
          warnings.push(
            `${filePath} has overly open permissions (${(info.mode & 0o777).toString(8)}). Run: chmod 600 "${filePath}"`,
          );
        }
      } catch {
        /* ignore stat failure */
      }
    }

    const parsed = parseDotEnv(content);
    for (const [key, value] of Object.entries(parsed)) {
      const existing = merged[key];
      if (existing === undefined || existing.trim().length === 0) {
        merged[key] = value;
        loadedKeys.push(key);
      }
    }
  }

  return {
    env: merged,
    path: loadedPaths[0] ?? candidatePaths[0] ?? primaryPath,
    loadedPaths,
    loaded: loadedPaths.length > 0,
    loadedKeys,
    warnings,
  };
}

const SUBPROCESS_SECRET_KEY_RE =
  /(?:^|_)(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|CLIENT_SECRET|PASSWORD)$/i;

/**
 * Strips API keys / secrets (and any keys loaded from `.env`) before passing `env`
 * to audio capture/playback subprocesses (ffmpeg, ffplay, or custom commands),
 * while preserving audio & desktop runtime variables (PATH, PULSE_*, PIPEWIRE_*, XDG_RUNTIME_DIR, etc.).
 */
export function sanitizeEnvForSubprocess(
  env: Readonly<Record<string, string | undefined>>,
  extraRedactedKeys: readonly string[] = [],
): Record<string, string | undefined> {
  const blocked = new Set(extraRedactedKeys);
  const out: Record<string, string | undefined> = {};
  for (const [key, value] of Object.entries(env)) {
    if (blocked.has(key) || SUBPROCESS_SECRET_KEY_RE.test(key)) continue;
    out[key] = value;
  }
  return out;
}
