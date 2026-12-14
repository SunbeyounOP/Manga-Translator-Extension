import {
  DEFAULT_SETTINGS,
  LOCAL_PROVIDER,
  SOURCE_LANGUAGES,
  TARGET_LANGUAGES,
  providerAllowedInMode,
  type AppSettings,
  type BackendMode,
  type HealthResponse,
  type ServiceStatus,
} from '../shared/types.js';
import { UI_LANGUAGES, languageLabel, normalizeUiLanguage, t, type I18nKey, type UiLanguage } from '../shared/i18n.js';

const STORAGE_KEY = 'manga_translator_settings';

type StoredSettings = Partial<Omit<AppSettings, 'config'>> & {
  config?: Partial<AppSettings['config']>;
};

type HealthState = 'checking' | 'ok' | 'error' | 'offline';

function qs<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id) as T;
  if (!el) throw new Error(`Missing element: #${id}`);
  return el;
}

const backendInput = qs<HTMLInputElement>('f-backend');
const sourceSelect = qs<HTMLSelectElement>('f-source');
const targetSelect = qs<HTMLSelectElement>('f-target');
const outsideTextToggle = qs<HTMLInputElement>('f-outside-text');
const textColorInput = qs<HTMLInputElement>('f-text-color');
const textColorAuto = qs<HTMLInputElement>('f-text-color-auto');
const scanBtn = qs<HTMLButtonElement>('btn-scan');
const autoBtn = qs<HTMLButtonElement>('btn-auto');
const saveBtn = qs<HTMLButtonElement>('btn-save');
const saveConfigBtn = qs<HTMLButtonElement>('btn-save-config');
const clearCacheBtn = qs<HTMLButtonElement>('btn-clear-cache');

const llmProviderSelect = qs<HTMLSelectElement>('f-llm-provider');
const baseUrlInput = qs<HTMLInputElement>('f-base-url');
const llmApiKeyInput = qs<HTMLInputElement>('f-llm-apikey');
const fetchModelsBtn = qs<HTMLButtonElement>('btn-fetch-models');
const modelPickerWrap = qs<HTMLDivElement>('model-picker-wrap');
const modelInput = qs<HTMLInputElement>('f-model');
const modelLoading = qs<HTMLDivElement>('model-loading');
const modelError = qs<HTMLDivElement>('model-error');
const modelHint = qs<HTMLDivElement>('model-hint');
const tempSlider = qs<HTMLInputElement>('f-temp');
const topPSlider = qs<HTMLInputElement>('f-topp');
const topKSlider = qs<HTMLInputElement>('f-topk');
const tempVal = qs<HTMLSpanElement>('val-temp');
const topPVal = qs<HTMLSpanElement>('val-topp');
const topKVal = qs<HTMLSpanElement>('val-topk');
const contextToggle = qs<HTMLInputElement>('f-context');
const reasoningSelect = qs<HTMLSelectElement>('f-reasoning');
const fallbackInputs = [qs<HTMLInputElement>('f-fallback-1'), qs<HTMLInputElement>('f-fallback-2')];
const instructionsInput = qs<HTMLTextAreaElement>('f-instructions');
const saveLlmBtn = qs<HTMLButtonElement>('btn-save-llm');
const uiLanguageSelect = qs<HTMLSelectElement>('f-ui-language');

const healthBadge = qs<HTMLSpanElement>('health-badge');
const statusEl = qs<HTMLDivElement>('popup-status');
const urlDisplay = qs<HTMLDivElement>('backend-url-display');
const localInfo = qs<HTMLDivElement>('local-info');
const localModelName = qs<HTMLElement>('local-model-name');
const serviceStatusList = qs<HTMLDListElement>('service-status');
const refreshStatusBtn = qs<HTMLButtonElement>('btn-refresh-status');

let settings: AppSettings = normalizeSettings();
let uiLanguage: UiLanguage = 'en';
let healthState: HealthState = 'checking';
let backendMode: BackendMode | undefined;
let lastServiceStatus: ServiceStatus | null | 'unavailable' | 'old' = null;
let isBound = false;

function normalizeSettings(raw?: StoredSettings): AppSettings {
  return {
    ...DEFAULT_SETTINGS,
    ...(raw ?? {}),
    uiLanguage: normalizeUiLanguage(raw?.uiLanguage),
    config: {
      ...DEFAULT_SETTINGS.config,
      ...(raw?.config ?? {}),
    },
  };
}

function populateSelect(el: HTMLSelectElement, options: readonly string[], selected: string): void {
  el.replaceChildren();
  for (const optionValue of options) {
    const option = document.createElement('option');
    option.value = optionValue;
    option.textContent = languageLabel(uiLanguage, optionValue);
    option.selected = optionValue === selected;
    el.appendChild(option);
  }
}

function populateUiLanguageSelect(selected: UiLanguage): void {
  uiLanguageSelect.replaceChildren();
  for (const language of UI_LANGUAGES) {
    const option = document.createElement('option');
    option.value = language.code;
    option.textContent = `${language.nativeName} (${language.name})`;
    option.selected = language.code === selected;
    uiLanguageSelect.appendChild(option);
  }
}

function renderLanguageSelects(): void {
  populateSelect(sourceSelect, SOURCE_LANGUAGES, settings.config.inputLanguage);
  populateSelect(targetSelect, TARGET_LANGUAGES, settings.config.outputLanguage);
}

function applyI18n(): void {
  document.documentElement.lang = uiLanguage;
  document.querySelectorAll<HTMLElement>('[data-i18n]').forEach((el) => {
    const key = el.dataset.i18n as I18nKey | undefined;
    if (key) el.textContent = t(uiLanguage, key);
  });
  document.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>('[data-i18n-placeholder]').forEach((el) => {
    const key = el.dataset.i18nPlaceholder as I18nKey | undefined;
    if (key) el.placeholder = t(uiLanguage, key);
  });
  setHealthState(healthState);
  setAutoButtonState(autoBtn.classList.contains('active'));
  updateProviderUi();
  renderServiceStatus();
}

function setHealthState(state: HealthState): void {
  healthState = state;
  healthBadge.className = state === 'ok' ? 'health-badge ok' : state === 'checking' ? 'health-badge' : 'health-badge err';
  const key: I18nKey =
    state === 'ok' ? 'healthOk' :
    state === 'error' ? 'healthError' :
    state === 'offline' ? 'healthOffline' :
    'healthChecking';
  const modeKey: I18nKey | null =
    backendMode === 'api' ? 'modeApi' :
    backendMode === 'local' ? 'modeLocal' :
    backendMode === 'both' ? 'modeBoth' :
    null;
  healthBadge.textContent = state === 'ok' && modeKey
    ? `${t(uiLanguage, key)} · ${t(uiLanguage, modeKey)}`
    : t(uiLanguage, key);
}

/** Show only the fields the selected provider uses, and warn on a backend-mode mismatch. */
function updateProviderUi(): void {
  const provider = llmProviderSelect.value;
  const isLocal = provider === LOCAL_PROVIDER;
  document.querySelectorAll<HTMLElement>('[data-api-only]').forEach((el) => { el.hidden = isLocal; });
  localInfo.hidden = !isLocal;

  const mismatch = healthState === 'ok' && !providerAllowedInMode(provider, backendMode);
  const warning = isLocal ? t(uiLanguage, 'warnLocalNeedsMode') : t(uiLanguage, 'warnApiNeedsMode');
  document.querySelectorAll<HTMLElement>('[data-mode-warning]').forEach((el) => {
    el.hidden = !mismatch;
    el.textContent = mismatch ? warning : '';
  });
}

function formatDuration(seconds: number): string {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = Math.floor(seconds % 60);
  return h > 0 ? `${h}h ${m}m` : m > 0 ? `${m}m ${s}s` : `${s}s`;
}

function formatAgo(epochSeconds: number | null): string {
  if (!epochSeconds) return '';
  return ` (${formatDuration(Math.max(0, Date.now() / 1000 - epochSeconds))})`;
}

function renderServiceStatus(): void {
  const rows: Array<[string, string, '' | 'ok' | 'err' | 'warn']> = [];
  const status = lastServiceStatus;
  if (status === 'unavailable') {
    rows.push(['Backend', t(uiLanguage, 'statusBackendDown'), 'err']);
  } else if (status === 'old') {
    rows.push(['Backend', t(uiLanguage, 'statusOldBackend'), 'warn']);
  } else if (status) {
    const modeKey: I18nKey = status.mode === 'local' ? 'modeLocal' : status.mode === 'both' ? 'modeBoth' : 'modeApi';
    rows.push(['Backend', `${t(uiLanguage, 'valRunning')} · v${status.version}`, 'ok']);
    rows.push([t(uiLanguage, 'statusMode'), t(uiLanguage, modeKey), '']);
    rows.push([t(uiLanguage, 'statusDevice'), status.device.toUpperCase(), '']);
    rows.push([t(uiLanguage, 'statusUptime'), formatDuration(status.uptime_seconds), '']);
    if (status.ollama) {
      const o = status.ollama;
      rows.push([
        t(uiLanguage, 'statusOllama'),
        o.reachable ? `${t(uiLanguage, 'valRunning')}${o.version ? ` · v${o.version}` : ''}` : t(uiLanguage, 'valNotReachable'),
        o.reachable ? 'ok' : 'err',
      ]);
      const modelState = !o.reachable ? '' :
        o.model_loaded ? t(uiLanguage, 'valModelLoaded') :
        o.model_installed ? t(uiLanguage, 'valModelIdle') :
        t(uiLanguage, 'valModelMissing', { model: o.model });
      rows.push([
        t(uiLanguage, 'statusModel'),
        `${o.model}${modelState ? ` — ${modelState}` : ''}`,
        !o.reachable ? '' : o.model_installed ? 'ok' : 'err',
      ]);
    }
    rows.push([
      t(uiLanguage, 'statusLoadedModels'),
      status.loaded_models.length ? status.loaded_models.join(', ') : t(uiLanguage, 'valNone'),
      '',
    ]);
    const r = status.requests;
    rows.push([
      t(uiLanguage, 'statusRequests'),
      t(uiLanguage, 'valRequests', { inFlight: r.in_flight, done: r.completed, failed: r.failed }),
      '',
    ]);
    if (r.last_page_seconds !== null) {
      rows.push([
        t(uiLanguage, 'statusLastPage'),
        `${r.last_page_seconds.toFixed(1)}s · ${r.last_page_provider ?? ''}${formatAgo(r.last_page_at)}`,
        '',
      ]);
    }
    if (r.last_error) {
      rows.push([t(uiLanguage, 'statusLastError'), `${r.last_error}${formatAgo(r.last_error_at)}`, 'err']);
    }
  }

  serviceStatusList.replaceChildren();
  for (const [label, value, cls] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = label;
    const dd = document.createElement('dd');
    dd.textContent = value;
    if (cls) dd.className = cls;
    serviceStatusList.append(dt, dd);
  }
}

async function refreshServiceStatus(): Promise<void> {
  const base = (backendInput.value.trim() || settings.backendUrl).replace(/\/$/, '');
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const response = await fetch(`${base}/status`, { signal: controller.signal });
    clearTimeout(timeout);
    if (response.status === 404) {
      lastServiceStatus = 'old';
    } else if (!response.ok) {
      lastServiceStatus = 'unavailable';
    } else {
      const status = (await response.json()) as ServiceStatus;
      lastServiceStatus = status;
      backendMode = status.mode;
      if (status.ollama?.model) localModelName.textContent = status.ollama.model;
      setHealthState('ok');
      updateProviderUi();
    }
  } catch {
    lastServiceStatus = 'unavailable';
  }
  renderServiceStatus();
}

function setAutoButtonState(active: boolean): void {
  autoBtn.classList.toggle('active', active);
  autoBtn.textContent = t(uiLanguage, active ? 'btnAutoOn' : 'btnAuto');
}

function initTabs(): void {
  document.querySelectorAll<HTMLButtonElement>('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      document.querySelectorAll('.tab-btn').forEach((b) => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach((p) => p.classList.remove('active'));
      btn.classList.add('active');
      const pane = document.getElementById(`tab-${btn.dataset.tab}`);
      pane?.classList.add('active');
      if (btn.dataset.tab === 'config') void refreshServiceStatus();
      await autoSave();
    });
  });
}

function initSliders(): void {
  tempSlider.addEventListener('input', () => { tempVal.textContent = Number(tempSlider.value).toFixed(2); });
  topPSlider.addEventListener('input', () => { topPVal.textContent = Number(topPSlider.value).toFixed(2); });
  topKSlider.addEventListener('input', () => { topKVal.textContent = topKSlider.value; });
}

async function init(): Promise<void> {
  initTabs();
  initSliders();
  window.addEventListener('blur', () => { void autoSave(); });
  window.addEventListener('beforeunload', () => { void autoSave(); });
  await loadAndBind();
}

async function loadAndBind(): Promise<void> {
  settings = await getSettings();
  uiLanguage = settings.uiLanguage;

  populateUiLanguageSelect(settings.uiLanguage);
  applyI18n();

  backendInput.value = settings.backendUrl;
  urlDisplay.textContent = settings.backendUrl.replace(/^https?:\/\//, '');
  renderLanguageSelects();
  outsideTextToggle.checked = settings.config.outsideTextEnabled ?? false;
  const textColor = settings.config.textColor ?? '#ffffff';
  textColorAuto.checked = textColor === 'auto';
  if (/^#[0-9a-f]{6}$/i.test(textColor)) textColorInput.value = textColor;
  textColorInput.disabled = textColorAuto.checked;

  llmProviderSelect.value = settings.config.provider;
  baseUrlInput.value = settings.config.baseUrl ?? '';
  llmApiKeyInput.value = settings.config.apiKey ?? '';
  modelInput.value = settings.config.modelName ?? '';
  tempSlider.value = String(settings.config.temperature);
  topPSlider.value = String(settings.config.topP);
  topKSlider.value = String(settings.config.topK);
  tempVal.textContent = Number(settings.config.temperature).toFixed(2);
  topPVal.textContent = Number(settings.config.topP).toFixed(2);
  topKVal.textContent = String(settings.config.topK);
  contextToggle.checked = settings.config.sendFullPageContext;
  reasoningSelect.value = settings.config.reasoningEffort === 'default' ? 'default' : 'fast';
  fallbackInputs.forEach((input, i) => { input.value = settings.config.fallbackModels?.[i] ?? ''; });
  instructionsInput.value = settings.config.specialInstructions ?? '';

  bind();
  updateProviderUi();
  await checkHealth(settings.backendUrl);
  void refreshServiceStatus();
}

function bind(): void {
  if (isBound) return;
  isBound = true;

  saveBtn.addEventListener('click', async () => { await saveAndReport('statusSettingsSaved'); });
  saveConfigBtn.addEventListener('click', async () => { await saveAndReport('statusSettingsSaved'); });
  saveLlmBtn.addEventListener('click', async () => { await saveAndReport('statusLlmSettingsSaved'); });

  textColorAuto.addEventListener('change', () => { textColorInput.disabled = textColorAuto.checked; });
  for (const el of [backendInput, sourceSelect, targetSelect, outsideTextToggle, textColorInput, textColorAuto]) {
    el.addEventListener('change', () => { void autoSave(); });
  }

  uiLanguageSelect.addEventListener('change', () => {
    uiLanguage = normalizeUiLanguage(uiLanguageSelect.value);
    settings = collectAllSettings();
    applyI18n();
    renderLanguageSelects();
    void autoSave();
  });

  fetchModelsBtn.addEventListener('click', async () => {
    const baseUrl = baseUrlInput.value.trim();
    if (!baseUrl) {
      showModelError(t(uiLanguage, 'errorEnterBaseUrl'));
      return;
    }
    await fetchAndShowModels(baseUrl, llmApiKeyInput.value.trim());
  });

  llmProviderSelect.addEventListener('change', () => {
    updateProviderUi();
    void autoSave();
  });
  refreshStatusBtn.addEventListener('click', () => { void refreshServiceStatus(); });
  for (const el of [baseUrlInput, modelInput, llmApiKeyInput, instructionsInput, ...fallbackInputs]) {
    el.addEventListener('change', () => { void autoSave(); });
  }
  for (const el of [tempSlider, topPSlider, topKSlider, contextToggle, reasoningSelect]) {
    el.addEventListener('change', () => { void autoSave(); });
  }

  scanBtn.addEventListener('click', async () => {
    scanBtn.disabled = true;
    setStatus(t(uiLanguage, 'statusOpeningScanner'), '');
    try {
      await autoSave();
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) throw new Error(t(uiLanguage, 'errorNoActiveTab'));
      const injected = await ensureContentScript(tab.id);
      if (!injected) throw new Error(t(uiLanguage, 'errorInjectContent'));
      const opened = await chrome.tabs.sendMessage(tab.id, { type: 'OPEN_SCANNER' });
      if (!opened?.ok) throw new Error(opened?.error ?? t(uiLanguage, 'errorScannerFailed'));
      setStatus(t(uiLanguage, 'statusScannerOpened'), 'ok');
      window.close();
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err), 'err');
      scanBtn.disabled = false;
    }
  });

  autoBtn.addEventListener('click', async () => {
    autoBtn.disabled = true;
    try {
      await autoSave();
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (!tab?.id) throw new Error(t(uiLanguage, 'errorNoActiveTab'));
      const injected = await ensureContentScript(tab.id);
      if (!injected) throw new Error(t(uiLanguage, 'errorInjectContent'));
      if (autoBtn.classList.contains('active')) {
        setStatus(t(uiLanguage, 'statusStoppingAuto'), '');
        await chrome.tabs.sendMessage(tab.id, { type: 'STOP_AUTO_TRANSLATE' });
        setStatus(t(uiLanguage, 'statusAutoStopped'), 'ok');
        setAutoButtonState(false);
      } else {
        setStatus(t(uiLanguage, 'statusStartingAuto'), '');
        await chrome.tabs.sendMessage(tab.id, { type: 'START_AUTO_TRANSLATE' });
        setStatus(t(uiLanguage, 'statusAutoActive'), 'ok');
        setAutoButtonState(true);
      }
    } catch (err) {
      setStatus(err instanceof Error ? err.message : String(err), 'err');
    } finally {
      autoBtn.disabled = false;
    }
  });

  clearCacheBtn.addEventListener('click', async () => {
    clearCacheBtn.disabled = true;
    setStatus(t(uiLanguage, 'statusClearingCache'), '');
    try {
      const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
      if (tab?.id) {
        await ensureContentScript(tab.id);
        await chrome.tabs.sendMessage(tab.id, { type: 'CLEAR_CACHE' } as never);
      }
      setStatus(t(uiLanguage, 'statusCacheCleared'), 'ok');
      setTimeout(() => { clearCacheBtn.disabled = false; }, 2000);
    } catch {
      setStatus(t(uiLanguage, 'statusCacheCleared'), 'ok');
      clearCacheBtn.disabled = false;
    }
  });

  void refreshAutoTranslateStatus();
}

async function saveAndReport(successKey: I18nKey): Promise<void> {
  setStatus(t(uiLanguage, 'statusSaving'), '');
  const saved = await autoSave();
  if (saved) {
    urlDisplay.textContent = settings.backendUrl.replace(/^https?:\/\//, '');
    setStatus(t(uiLanguage, successKey), 'ok');
    await checkHealth(settings.backendUrl);
  } else {
    setStatus(t(uiLanguage, 'statusSaveFailed'), 'err');
  }
}

async function refreshAutoTranslateStatus(): Promise<void> {
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (tab?.id) {
      await ensureContentScript(tab.id);
      const status = await chrome.tabs.sendMessage(tab.id, { type: 'GET_AUTO_TRANSLATE_STATUS' });
      if (status?.active) setAutoButtonState(true);
    }
  } catch {
    /* ignore */
  }
}

async function fetchAndShowModels(baseUrl: string, apiKey: string): Promise<void> {
  hideModelFeedback();
  modelLoading.style.display = 'flex';
  fetchModelsBtn.disabled = true;

  try {
    const models = await listModels(baseUrl, apiKey);
    if (!models || models.length === 0) {
      showModelHint(t(uiLanguage, 'modelNoModels'));
      return;
    }
    switchToModelSelect(models);
  } catch (err) {
    showModelError(err instanceof Error ? err.message : String(err));
  } finally {
    modelLoading.style.display = 'none';
    fetchModelsBtn.disabled = false;
  }
}

function switchToModelSelect(models: string[]): void {
  const currentModel = modelInput.value.trim();
  const select = document.createElement('select');
  select.id = 'f-model-select';
  select.className = 'model-select';
  select.replaceChildren();
  for (const model of models) {
    const option = document.createElement('option');
    option.value = model;
    option.textContent = model;
    select.appendChild(option);
  }
  if (currentModel && models.includes(currentModel)) {
    select.value = currentModel;
  } else if (models.length > 0) {
    select.value = models[0] ?? '';
  }

  modelPickerWrap.querySelector('#f-model-select')?.remove();
  modelPickerWrap.appendChild(select);

  select.addEventListener('change', () => {
    modelInput.value = select.value;
    void autoSave();
  });

  if (!currentModel) {
    modelInput.value = select.value;
    void autoSave();
  }
  hideModelFeedback();
  showModelHint(t(uiLanguage, 'modelFound', { count: models.length }));
}

function showModelError(msg: string): void {
  modelError.textContent = msg;
  modelError.style.display = 'block';
  modelHint.style.display = 'none';
}

function showModelHint(msg: string): void {
  modelHint.textContent = msg;
  modelHint.style.display = 'block';
  modelError.style.display = 'none';
}

function hideModelFeedback(): void {
  modelError.style.display = 'none';
  modelHint.style.display = 'none';
}

async function listModels(baseUrl: string, apiKey: string): Promise<string[]> {
  return new Promise((resolve, reject) => {
    const tid = setTimeout(() => reject(new Error(t(uiLanguage, 'listModelsTimeout'))), 30000);
    chrome.runtime.sendMessage(
      { type: 'LIST_MODELS', baseUrl, apiKey },
      (resp: unknown) => {
        clearTimeout(tid);
        const lastError = chrome.runtime.lastError;
        if (lastError) {
          reject(new Error(`extension: ${lastError.message}`));
          return;
        }
        const r = resp as { models?: string[]; error?: string };
        if (r.error) reject(new Error(r.error));
        else resolve(r.models ?? []);
      },
    );
  });
}

async function autoSave(): Promise<boolean> {
  const next = collectAllSettings();
  const saved = await saveSettings(next);
  if (saved) settings = next;
  return saved;
}

function collectAllSettings(): AppSettings {
  const model = modelInput.value.trim();
  return {
    ...settings,
    backendUrl: backendInput.value.trim() || DEFAULT_SETTINGS.backendUrl,
    uiLanguage: normalizeUiLanguage(uiLanguageSelect.value),
    config: {
      ...settings.config,
      inputLanguage: sourceSelect.value,
      outputLanguage: targetSelect.value,
      provider: llmProviderSelect.value,
      baseUrl: baseUrlInput.value.trim() || undefined,
      modelName: model || undefined,
      apiKey: llmApiKeyInput.value.trim() || undefined,
      temperature: parseFloat(tempSlider.value),
      topP: parseFloat(topPSlider.value),
      topK: parseInt(topKSlider.value, 10),
      sendFullPageContext: contextToggle.checked,
      reasoningEffort: reasoningSelect.value,
      fallbackModels: fallbackInputs.map((input) => input.value.trim()).filter(Boolean),
      textColor: textColorAuto.checked ? 'auto' : textColorInput.value,
      outsideTextEnabled: outsideTextToggle.checked,
      specialInstructions: instructionsInput.value.trim() || undefined,
    },
  };
}

async function getSettings(): Promise<AppSettings> {
  const result = await chrome.storage.local.get(STORAGE_KEY);
  return normalizeSettings(result[STORAGE_KEY] as StoredSettings | undefined);
}

async function saveSettings(nextSettings: AppSettings): Promise<boolean> {
  try {
    await chrome.storage.local.set({ [STORAGE_KEY]: nextSettings });
    return true;
  } catch {
    return false;
  }
}

async function checkHealth(backendUrl: string): Promise<void> {
  setHealthState('checking');
  try {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 5000);
    const response = await fetch(`${backendUrl.replace(/\/$/, '')}/health`, {
      method: 'GET',
      signal: controller.signal,
    });
    clearTimeout(timeout);
    if (response.ok) {
      const health = (await response.json().catch(() => ({}))) as Partial<HealthResponse>;
      backendMode = health.mode;
    } else {
      backendMode = undefined;
    }
    setHealthState(response.ok ? 'ok' : 'error');
  } catch {
    backendMode = undefined;
    setHealthState('offline');
  }
  updateProviderUi();
}

async function ensureContentScript(tabId: number): Promise<boolean> {
  const pingContentScript = async (): Promise<boolean> => {
    try {
      const ping = await chrome.tabs.sendMessage(tabId, { type: 'PING' });
      return Boolean(ping?.ok);
    } catch {
      return false;
    }
  };

  if (await pingContentScript()) return true;

  try {
    await chrome.scripting.executeScript({
      target: { tabId },
      files: ['content-script/index.js'],
    });
    return await pingContentScript();
  } catch {
    return false;
  }
}

function setStatus(message: string, type: '' | 'ok' | 'err'): void {
  statusEl.textContent = message;
  statusEl.className = type;
}

void init();
