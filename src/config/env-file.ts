import { readFile, stat } from 'node:fs/promises';
import { homedir } from 'node:os';
import { join } from 'node:path';

export interface LoadedEnvResult {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly path: string;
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

function stripInlineComment(raw: string): string {
  const hashIndex = raw.indexOf(' #');
  return hashIndex >= 0 ? raw.slice(0, hashIndex).trim() : raw.trim();
}

export function parseDotEnv(content: string): Record<string, string> {
  const result: Record<string, string> = {};
  for (const rawLine of content.split(/\r?\n/)) {
    let line = rawLine.trim();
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
 * Loads `~/.config/pi-voice-bridge/.env` (if present) and merges it underneath `baseEnv`.
 * Shell environment variables ALWAYS take precedence over `.env`, and `process.env` is not mutated.
 */
export async function loadMergedEnv(
  baseEnv: Readonly<Record<string, string | undefined>> = process.env,
  envFilePath = resolveEnvFilePath(baseEnv),
): Promise<LoadedEnvResult> {
  const warnings: string[] = [];
  let content: string;
  try {
    content = await readFile(envFilePath, 'utf8');
  } catch (err) {
    const code = (err as NodeJS.ErrnoException | undefined)?.code;
    if (code === 'ENOENT') {
      return { env: baseEnv, path: envFilePath, loaded: false, loadedKeys: [], warnings };
    }
    warnings.push(`Failed to read ${envFilePath}: ${err instanceof Error ? err.message : String(err)}`);
    return { env: baseEnv, path: envFilePath, loaded: false, loadedKeys: [], warnings };
  }

  if (process.platform !== 'win32') {
    try {
      const info = await stat(envFilePath);
      if ((info.mode & 0o077) !== 0) {
        warnings.push(
          `${envFilePath} has overly open permissions (${(info.mode & 0o777).toString(8)}). Run: chmod 600 "${envFilePath}"`,
        );
      }
    } catch {
      /* ignore stat failure */
    }
  }

  const parsed = parseDotEnv(content);
  const merged: Record<string, string | undefined> = { ...baseEnv };
  const loadedKeys: string[] = [];

  for (const [key, value] of Object.entries(parsed)) {
    const existing = merged[key];
    if (existing === undefined || existing.trim().length === 0) {
      merged[key] = value;
      loadedKeys.push(key);
    }
  }

  return {
    env: merged,
    path: envFilePath,
    loaded: true,
    loadedKeys,
    warnings,
  };
}
