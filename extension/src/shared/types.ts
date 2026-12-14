/* Shared types between content script, background, and popup. */

import type { UiLanguage } from './i18n.js';

export interface TranslateConfig {
  inputLanguage: string;
  outputLanguage: string;
  provider: string;
  baseUrl?: string;     // for OpenAI-Compatible provider
  modelName?: string;
  apiKey?: string;
  temperature: number;
  topP: number;
  topK: number;
  maxTokens?: number;
  translationMode: 'one-step' | 'two-step';
  ocrMethod: 'LLM' | 'manga-ocr' | 'paddleocr-vl';
  reasoningEffort?: string;
  fallbackModels?: string[]; // up to 2, same provider/API key as modelName
  textColor?: string;        // '#rrggbb' or 'auto'
  specialInstructions?: string;
  fontDir?: string;
  maxFontSize: number;
  minFontSize: number;
  supersamplingFactor: number;
  sendFullPageContext: boolean;
  imageDetail: string;
  outsideTextEnabled: boolean;
}

export interface BubbleInfo {
  bbox: [number, number, number, number];
  confidence: number;
  originalText?: string;
  translatedText: string;
}

export interface TranslateResponse {
  translated_image: string; // raw base64
  bubbles: BubbleInfo[];
  processing_time_seconds: number;
  source_language: string;
  target_language: string;
  provider: string;
}

export interface TranslateBatchItemResponse {
  id?: string;
  translated_image?: string;
  bubbles: BubbleInfo[];
  error?: string;
  processing_time_seconds?: number;
}

export interface TranslateBatchResponse {
  results: TranslateBatchItemResponse[];
  total_time_seconds: number;
  success_count: number;
  error_count: number;
}

export interface HealthResponse {
  status: string;
  version: string;
  backend_version: string;
  gpu_available: boolean;
  device: string;
  cuda_available: boolean;
  mode?: BackendMode; // missing on backends older than the Local provider
}

/** How the backend was started (./start-backend.sh --mode ...). */
export type BackendMode = 'api' | 'local' | 'both';

/** Runs OCR + an Ollama translation model on the user's machine (backend mode local/both). */
export const LOCAL_PROVIDER = 'Local';

/** Whether a backend started in `mode` can serve `provider`. Unknown mode: assume yes. */
export function providerAllowedInMode(provider: string, mode: BackendMode | undefined): boolean {
  if (!mode || mode === 'both') return true;
  return mode === 'local' ? provider === LOCAL_PROVIDER : provider !== LOCAL_PROVIDER;
}

export interface ServiceStatus {
  status: string;
  version: string;
  mode: BackendMode;
  device: string;
  uptime_seconds: number;
  providers: string[];
  loaded_models: string[];
  requests: {
    in_flight: number;
    completed: number;
    failed: number;
    last_page_seconds: number | null;
    last_page_provider: string | null;
    last_page_at: number | null;
    last_error: string | null;
    last_error_at: number | null;
  };
  ollama: null | {
    url: string;
    model: string;
    reachable: boolean;
    version: string | null;
    model_installed: boolean;
    model_loaded: boolean;
    error?: string;
  };
}

export interface TranslateRequest {
  image: string; // raw base64 (no data: prefix)
  input_language: string;
  output_language: string;
  provider: string;
  base_url?: string;   // for OpenAI-Compatible provider
  model_name?: string;
  api_key?: string;
  temperature: number;
  top_p: number;
  top_k: number;
  max_tokens?: number;
  translation_mode: 'one-step' | 'two-step';
  ocr_method: 'LLM' | 'manga-ocr' | 'paddleocr-vl';
  reasoning_effort?: string;
  fallback_models?: string[];
  text_color?: string;
  special_instructions?: string;
  font_dir?: string;
  max_font_size: number;
  min_font_size: number;
  supersampling_factor: number;
  send_full_page_context: boolean;
  image_detail: string;
  outside_text_enabled: boolean;
}

export interface UrlPattern {
  baseUrl: string;
  pageNumber: number;
  padding: number;
  extension: string;
}

export interface ChapterCollectionResult {
  totalPages: number;
  foundUrls: string[];
  confirmedUrls: string[];
  pattern: UrlPattern | null;
}

export interface AppSettings {
  backendUrl: string;
  autoDetect: boolean;
  showBubbleBboxes: boolean;
  uiLanguage: UiLanguage;
  config: TranslateConfig;
}

export const DEFAULT_SETTINGS: AppSettings = {
  backendUrl: 'http://localhost:7677',
  autoDetect: false,
  showBubbleBboxes: false,
  uiLanguage: 'en',
  config: {
    inputLanguage: 'Japanese',
    outputLanguage: 'English',
    provider: 'Google',
    temperature: 0.1,
    topP: 0.95,
    topK: 1,
    translationMode: 'one-step',
    ocrMethod: 'LLM',
    reasoningEffort: 'fast',
    fallbackModels: [],
    textColor: '#ffffff',
    maxFontSize: 16,
    minFontSize: 8,
    supersamplingFactor: 4,
    sendFullPageContext: true,
    imageDetail: 'auto',
    outsideTextEnabled: false,
  },
};

export const LANGUAGES = [
  'Japanese', 'Korean', 'Chinese (Simplified)', 'Chinese (Traditional)',
  'English', 'Afrikaans', 'Albanian', 'Arabic', 'Armenian', 'Bengali',
  'Bosnian', 'Bulgarian', 'Catalan', 'Croatian', 'Czech', 'Danish',
  'Dutch', 'Estonian', 'Persian (Farsi)', 'Finnish', 'French', 'Galician',
  'Georgian', 'German', 'Greek', 'Gujarati', 'Hebrew', 'Hindi',
  'Hungarian', 'Icelandic', 'Indonesian', 'Italian', 'Kannada',
  'Latvian', 'Lithuanian', 'Malay', 'Marathi', 'Norwegian', 'Polish',
  'Portuguese', 'Punjabi', 'Romanian', 'Russian', 'Serbian (Cyrillic)',
  'Serbian (Latin)', 'Slovak', 'Slovenian', 'Spanish', 'Swahili',
  'Swedish', 'Tamil', 'Telugu', 'Filipino (Tagalog)', 'Turkish',
  'Ukrainian', 'Urdu', 'Uzbek', 'Vietnamese', 'Welsh',
] as const;

export const SOURCE_LANGUAGES = ['Auto', 'Japanese', 'Korean', 'Chinese', 'English', 'Vietnamese'] as const;
export const TARGET_LANGUAGES = ['Japanese', 'Korean', 'English', 'Vietnamese'] as const;

export const PROVIDERS = [
  'Google', 'OpenAI', 'Anthropic', 'xAI', 'DeepSeek',
  'Z.ai', 'Moonshot AI', 'OpenRouter', 'OpenAI-Compatible', LOCAL_PROVIDER,
] as const;
