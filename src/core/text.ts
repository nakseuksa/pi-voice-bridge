export type ExtractedAssistantResult =
  | { readonly kind: 'speakable'; readonly text: string; readonly truncated: boolean }
  | { readonly kind: 'failed'; readonly stopReason: 'error' | 'aborted' }
  | { readonly kind: 'skip' };

export const SUMMARY_MAX_INPUT_CHARS = 8_000;
const SUMMARY_HEAD_CHARS = 2_000;
export const EMPTY_FALLBACK_SPEECH = '结果已输出到终端，请查看。';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isPrivateAgentText(text: string): boolean {
  const trimmed = text.trimStart();
  return trimmed.startsWith('[ANALYSIS]') || trimmed.startsWith('[COMMENTARY]');
}

function extractTextBlocks(content: unknown): string {
  if (typeof content === 'string') return content.trim();
  if (!Array.isArray(content)) return '';

  const parts: string[] = [];
  for (const block of content) {
    if (!isRecord(block)) continue;
    // Strictly keep only type === 'text' blocks; drop thinking, toolCall, image, etc.
    if (block.type === 'text' && typeof block.text === 'string' && block.text.trim().length > 0) {
      parts.push(block.text.trim());
    }
  }
  return parts.join('\n').trim();
}

/**
 * Inspects the last assistant message from the settled turn cycle.
 * Never falls back to an earlier assistant message if the final one failed/aborted.
 */
export function extractFinalAssistantMessage(
  messages: readonly unknown[],
): ExtractedAssistantResult {
  let lastAssistant: Record<string, unknown> | undefined;
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const candidate = messages[i];
    if (isRecord(candidate) && candidate.role === 'assistant') {
      lastAssistant = candidate;
      break;
    }
  }

  if (!lastAssistant) return { kind: 'skip' };

  const stopReason = typeof lastAssistant.stopReason === 'string' ? lastAssistant.stopReason : undefined;
  if (stopReason === 'error' || stopReason === 'aborted' || stopReason === 'cancelled') {
    return { kind: 'failed', stopReason: stopReason === 'error' ? 'error' : 'aborted' };
  }
  if (lastAssistant.errorMessage || lastAssistant.error) {
    return { kind: 'failed', stopReason: 'error' };
  }
  if (stopReason === 'toolUse') {
    return { kind: 'skip' };
  }

  const text = extractTextBlocks(lastAssistant.content);
  if (!text || isPrivateAgentText(text)) {
    return { kind: 'skip' };
  }

  return {
    kind: 'speakable',
    text,
    truncated: stopReason === 'length',
  };
}

/**
 * Redacts common credential/secret patterns before sending text to cloud summarizers or TTS.
 */
export function redactSecrets(text: string): string {
  return text
    .replace(/-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+ PRIVATE KEY-----/g, '[已隐藏私钥]')
    .replace(/\bBearer\s+[A-Za-z0-9._~+/-]{8,}=*/gi, 'Bearer [已隐藏凭证]')
    .replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b/g, '[已隐藏令牌]')
    .replace(/\b(sk-(?:proj-|or-|sp-)?[A-Za-z0-9_-]{8,})\b/g, '[已隐藏密钥]')
    .replace(/\b((?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,})\b/g, '[已隐藏密钥]')
    .replace(/\bAIza[0-9A-Za-z_-]{30,}\b/g, '[已隐藏密钥]')
    .replace(/\bAKIA[0-9A-Z]{16}\b/g, '[已隐藏密钥]')
    .replace(/\b(gh[pousr]_[A-Za-z0-9_]{16,}|github_pat_[A-Za-z0-9_]{20,})\b/g, '[已隐藏令牌]')
    .replace(/\b((?:xox[bapre]|xapp)-[A-Za-z0-9-]{10,})\b/g, '[已隐藏令牌]')
    .replace(
      /\b([A-Z][A-Z0-9_]*(?:API_KEY|SECRET_KEY|ACCESS_TOKEN|AUTH_TOKEN|PRIVATE_KEY|PASSWORD))\s*=\s*["']?[^\s"']{8,}["']?/g,
      '$1=[已隐藏密钥]',
    )
    .replace(/([a-zA-Z][a-zA-Z0-9+.-]*:\/\/)([^/\s:@]+):([^/\s@]+)@/g, '$1[已隐藏凭证]@');
}

function hasMarkdownTable(text: string): boolean {
  return /^\|.+\|\s*\n\|[\s:|-]+\|/m.test(text);
}

function hasLongUrlOrPath(text: string): boolean {
  const urlOrPath = /(?:https?:\/\/\S+|(?:\/[\w.@+-]+){3,}|[A-Za-z]:\\(?:[\w.@+-]+\\){2,}[\w.@+-]+)/g;
  for (const match of text.matchAll(urlOrPath)) {
    if ((match[0]?.length ?? 0) > 40) return true;
  }
  return false;
}

function stripInlineMarkdown(text: string): string {
  return text
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/\*\*(?!\s)(.+?)(?<!\s)\*\*/g, '$1')
    .replace(/(?<![\w])__(?!\s)(.+?)(?<!\s)__(?![\w])/g, '$1')
    .replace(/(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)/g, '$1')
    .replace(/(?<![\w_])_(?!\s)(.+?)(?<!\s)_(?![\w_])/g, '$1')
    .replace(/~~(.*?)~~/g, '$1')
    .replace(/^\s{0,3}#{1,6}\s+/gm, '')
    .replace(/^\s*>\s?/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Fast-path bypass: skips Summarizer when reply is short plain prose without code/tables/long paths.
 */
export function canBypassSummary(
  text: string,
  options: { readonly bypassMaxChars: number; readonly truncated: boolean },
): { readonly bypass: boolean; readonly spokenText?: string } {
  if (options.truncated || options.bypassMaxChars <= 0) {
    return { bypass: false };
  }
  if (text.includes('```') || hasMarkdownTable(text) || hasLongUrlOrPath(text)) {
    return { bypass: false };
  }
  const cleaned = stripInlineMarkdown(text);
  if (!cleaned || cleaned.length > options.bypassMaxChars) {
    return { bypass: false };
  }
  return { bypass: true, spokenText: cleaned };
}

/**
 * Truncates long assistant replies by preserving head (2000 chars) + tail (6000 chars)
 * so final conclusions at the end are never lost.
 */
export function truncateForSummary(
  text: string,
  maxChars = SUMMARY_MAX_INPUT_CHARS,
): string {
  if (text.length <= maxChars) return text;
  const head = Math.min(SUMMARY_HEAD_CHARS, Math.floor(maxChars * 0.25));
  const tail = Math.max(0, maxChars - head);
  return `${text.slice(0, head)}\n...[中间已省略]...\n${text.slice(text.length - tail)}`;
}

/**
 * Local fallback cleaner used when Summarizer fails/times out or provider === 'none'.
 * Strips fenced code blocks, tables, URLs, and Markdown syntax; slices 1-2 sentences <= maxChars.
 */
export function fallbackCleanMarkdown(text: string, maxChars = 80): string {
  const withoutCode = text.replace(/```[\s\S]*?```/g, ' ');
  const withoutTables = withoutCode
    .split('\n')
    .filter((line) => !/^\s*\|.*\|\s*$/.test(line))
    .join('\n');
  const withoutUrls = withoutTables.replace(/https?:\/\/\S+/g, '');
  const cleaned = stripInlineMarkdown(withoutUrls);

  if (!cleaned) return EMPTY_FALLBACK_SPEECH;
  if (cleaned.length <= maxChars) return cleaned;

  // Prefer slicing at the end of the first 1-2 complete sentences within maxChars.
  const sentenceMatches = cleaned.match(/[^。！？!?.\n]+[。！？!?.]?/g) ?? [cleaned];
  let acc = '';
  for (const sentence of sentenceMatches) {
    const candidate = `${acc}${sentence}`.trim();
    if (candidate.length <= maxChars) {
      acc = candidate;
      if (acc.length >= Math.floor(maxChars * 0.5)) break;
    } else {
      break;
    }
  }

  if (acc.length > 0) return acc;
  return `${cleaned.slice(0, Math.max(1, maxChars - 1)).trimEnd()}…`;
}
