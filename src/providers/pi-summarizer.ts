import { buildSummarySystemPrompt } from '../config/prompts.ts';
import { fallbackCleanMarkdown } from '../core/text.ts';
import { combineSignals, ProviderError, type SummarizeRequest, type SummarizerProvider } from './types.ts';

export type PiCompleteFn = (input: {
  readonly systemPrompt: string;
  readonly userText: string;
  readonly maxTokens: number;
  readonly signal: AbortSignal;
}) => Promise<string>;

export function createPiSummarizerProvider(options: {
  readonly complete: PiCompleteFn;
  readonly timeoutMs: number;
  readonly maxTokens: number;
}): SummarizerProvider {
  return {
    id: 'pi',
    async summarize(request: SummarizeRequest): Promise<string> {
      const systemPrompt = buildSummarySystemPrompt({
        ...(request.styleInstructions !== undefined ? { styleInstructions: request.styleInstructions } : {}),
        ...(request.maxSentences !== undefined ? { maxSentences: request.maxSentences } : {}),
        ...(request.truncatedNotice !== undefined ? { truncatedNotice: request.truncatedNotice } : {}),
      });
      const signal = combineSignals(request.signal, options.timeoutMs);
      try {
        const result = await options.complete({
          systemPrompt,
          userText: request.text,
          maxTokens: request.maxTokens ?? options.maxTokens,
          signal,
        });
        return result.trim();
      } catch (err) {
        throw new ProviderError({
          code: err instanceof Error && (err.name === 'AbortError' || err.name === 'TimeoutError') ? 'timeout' : 'network',
          provider: 'pi',
          message: `Pi model summarizer failed: ${err instanceof Error ? err.message : String(err)}`,
        });
      }
    },
  };
}

export function createNoneSummarizerProvider(fallbackMaxChars = 80): SummarizerProvider {
  return {
    id: 'none',
    async summarize(request: SummarizeRequest): Promise<string> {
      return fallbackCleanMarkdown(request.text, fallbackMaxChars);
    },
  };
}
