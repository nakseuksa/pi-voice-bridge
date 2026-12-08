import assert from 'node:assert/strict';
import { chmod, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import { loadMergedEnv, parseDotEnv, resolveEnvFilePath } from '../src/config/env-file.ts';

describe('Local .env file loading', () => {
  it('parses comments, export prefix, quotes, and inline comments', () => {
    const parsed = parseDotEnv(`
# comment line
OPENROUTER_API_KEY="sk-or-quoted-value"
export QWEN_TOKEN_PLAN_API_KEY='sk-sp-single-quoted'
DASHSCOPE_API_KEY=sk-plain-value # trailing comment
EMPTY_KEY=
`);
    assert.deepEqual(parsed, {
      OPENROUTER_API_KEY: 'sk-or-quoted-value',
      QWEN_TOKEN_PLAN_API_KEY: 'sk-sp-single-quoted',
      DASHSCOPE_API_KEY: 'sk-plain-value',
    });
  });

  it('merges .env under shell env (shell takes precedence) and warns on loose permissions', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-env-'));
    try {
      const envPath = join(dir, '.env');
      await writeFile(
        envPath,
        'OPENROUTER_API_KEY=sk-or-from-file\nDASHSCOPE_API_KEY=sk-dash-from-file\n',
        'utf8',
      );
      await chmod(envPath, 0o644);

      const loaded = await loadMergedEnv(
        { OPENROUTER_API_KEY: 'sk-or-from-shell' },
        envPath,
      );
      assert.equal(loaded.loaded, true);
      assert.equal(loaded.env.OPENROUTER_API_KEY, 'sk-or-from-shell');
      assert.equal(loaded.env.DASHSCOPE_API_KEY, 'sk-dash-from-file');
      assert.deepEqual(loaded.loadedKeys, ['DASHSCOPE_API_KEY']);
      assert.ok(loaded.warnings.some((w) => w.includes('chmod 600')));

      await chmod(envPath, 0o600);
      const strictLoaded = await loadMergedEnv({}, envPath);
      assert.equal(strictLoaded.warnings.length, 0);
      assert.equal(strictLoaded.env.OPENROUTER_API_KEY, 'sk-or-from-file');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('resolves XDG_CONFIG_HOME/.env path cleanly and supports multi-path fallback precedence', async () => {
    assert.equal(
      resolveEnvFilePath({ XDG_CONFIG_HOME: '/tmp/xdg' }),
      '/tmp/xdg/pi-voice-bridge/.env',
    );

    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-env-multi-'));
    try {
      const first = join(dir, 'first.env');
      const second = join(dir, 'second.env');
      await writeFile(first, 'OPENROUTER_API_KEY=\nDASHSCOPE_API_KEY=sk-first\n', 'utf8');
      await writeFile(second, 'OPENROUTER_API_KEY=sk-or-second\nDASHSCOPE_API_KEY=sk-second\n', 'utf8');
      await chmod(first, 0o600);
      await chmod(second, 0o600);

      const loaded = await loadMergedEnv({}, [first, second]);
      assert.equal(loaded.env.DASHSCOPE_API_KEY, 'sk-first');
      assert.equal(loaded.env.OPENROUTER_API_KEY, 'sk-or-second');
      assert.deepEqual(loaded.loadedPaths, [first, second]);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
