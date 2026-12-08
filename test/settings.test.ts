import assert from 'node:assert/strict';
import { lstat, mkdtemp, readFile, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import {
  DEFAULT_SETTINGS,
  SettingsSecurityError,
  loadSettings,
  normalizeSettings,
  resolveEndpointUrl,
  resolveLocalEndpointUrl,
  resolveSettingsPath,
  saveSettings,
  scanSecrets,
} from '../src/config/settings.ts';

describe('Settings schema, security boundary, and atomic symlink write', () => {
  it('resolves XDG_CONFIG_HOME before ~/.config', () => {
    const custom = resolveSettingsPath({ XDG_CONFIG_HOME: '/tmp/my-xdg' });
    assert.equal(custom, '/tmp/my-xdg/pi-voice-bridge/settings.json');
  });

  it('enforces Base URL precedence (env > setting > builtin) and HTTPS only', () => {
    const fromEnv = resolveEndpointUrl(
      'https://env.example.com/',
      'https://setting.example.com',
      'https://builtin.example.com',
      'test',
    );
    assert.equal(fromEnv.url, 'https://env.example.com');
    assert.equal(fromEnv.diagnostic, undefined);

    const httpRejected = resolveEndpointUrl(
      'http://insecure.example.com',
      undefined,
      'https://builtin.example.com',
      'test',
    );
    assert.equal(httpRejected.url, 'https://builtin.example.com');
    assert.ok(httpRejected.diagnostic?.includes('https://'));

    // Local ASR allows loopback http:// only and rejects non-loopback http://
    const loopbackOk = resolveLocalEndpointUrl(
      'http://127.0.0.1:8787/v1/',
      undefined,
      'http://127.0.0.1:8787/v1',
      'local ASR',
    );
    assert.equal(loopbackOk.url, 'http://127.0.0.1:8787/v1');
    assert.equal(loopbackOk.diagnostic, undefined);

    const remoteHttpRejected = resolveLocalEndpointUrl(
      'http://192.168.1.50:8787/v1',
      undefined,
      'http://127.0.0.1:8787/v1',
      'local ASR',
    );
    assert.equal(remoteHttpRejected.url, 'http://127.0.0.1:8787/v1');
    assert.ok(remoteHttpRejected.diagnostic?.includes('loopback'));
  });

  it('detects forbidden secret keys & secret values without false positive on qwenTokenPlanBaseUrl', () => {
    const findings = scanSecrets({
      endpoints: {
        qwenTokenPlanBaseUrl: 'https://token-plan.maas.qianwenaiapi.com',
      },
      apiKey: 'not-even-sk',
      nested: {
        note: 'sk-sp-1234567890abcdef',
      },
    });
    assert.deepEqual(
      findings.map((f) => f.path).sort(),
      ['apiKey', 'nested.note'],
    );
  });

  it('clamps invalid ranges and ignores sensitive keys on normalize', () => {
    const result = normalizeSettings({
      vad: { threshold: 0.05 },
      endpoints: { dashscopeBaseUrl: 'http://bad.local' },
      OPENROUTER_API_KEY: 'sk-or-1234567890abcdef',
    });
    assert.equal(result.settings.vad.threshold, DEFAULT_SETTINGS.vad.threshold);
    assert.equal(result.settings.endpoints.dashscopeBaseUrl, DEFAULT_SETTINGS.endpoints.dashscopeBaseUrl);
    assert.equal(result.secretFindings.length, 1);
  });

  it('preserves symlinks on atomic 0600 write and supports stripSecrets recovery', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'pi-voice-settings-'));
    try {
      const realTarget = join(dir, 'dotfiles-settings.json');
      const linkPath = join(dir, 'settings.json');
      await writeFile(realTarget, JSON.stringify({ apiKey: 'sk-1234567890', inputMode: 'manual' }), 'utf8');
      await symlink(realTarget, linkPath);

      const loaded = await loadSettings(linkPath);
      assert.equal(loaded.loaded, true);
      assert.equal(loaded.secretFindings.length, 1);

      // Refuses overwrite when existing file holds secret
      await assert.rejects(
        () => saveSettings({ ...DEFAULT_SETTINGS, inputMode: 'vad' }, linkPath),
        (err: unknown) => err instanceof SettingsSecurityError,
      );

      // With stripSecrets: true, cleans secret and preserves symlink!
      await saveSettings({ ...DEFAULT_SETTINGS, inputMode: 'vad' }, linkPath, { stripSecrets: true });

      const linkStat = await lstat(linkPath);
      assert.equal(linkStat.isSymbolicLink(), true);

      const savedRaw = JSON.parse(await readFile(realTarget, 'utf8')) as Record<string, unknown>;
      assert.equal(savedRaw.inputMode, 'vad');
      assert.equal('apiKey' in savedRaw, false);
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
