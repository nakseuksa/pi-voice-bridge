export interface SummaryPromptOptions {
  readonly styleInstructions?: string;
  readonly maxSentences?: number;
  readonly truncatedNotice?: boolean;
}

export function buildSummarySystemPrompt(options: SummaryPromptOptions = {}): string {
  const maxSentences = options.maxSentences ?? 3;
  const rules: string[] = [
    '你是一个编程助手的语音播报改写器。请把下面助手的 Markdown 回复改写成适合直接朗读的自然口语。',
    `输出长度严格控制在 1 到 ${String(maxSentences)} 句简短口语之内，不要分点列表，不要输出任何 Markdown 标记。`,
    '语言跟随原文（中文回复用自然中文并保留常见英文技术词，英文回复用自然英文）。',
    '严禁朗读代码块、diff、表格、URL、长文件路径或反引号等格式符号。',
    '如果原文主要包含代码、大段日志或命令输出，只概括核心结论并提示用户在终端查看细节。',
    '忠实性红线：严禁捏造原文没有的结果；原文中的「失败、报错、未完成、需要用户确认、存在风险、已截断」等状态必须准确传达，绝不能把失败或未完成改写成成功。',
  ];

  if (options.truncatedNotice) {
    rules.push('本次回复因长度限制被截断，请在末尾简短提醒用户回复已截断、完整内容请查看终端。');
  }

  const style = options.styleInstructions?.trim();
  if (style) {
    rules.push(`播报风格要求（不得违反上述忠实性红线）：${style}`);
  }

  return rules.join('\n');
}
