/**
 * js/chat.js — Offline TOLC-8 Lattice Chat
 * v14.18.0  •  Optional Passphrase Encryption + full Priority 2
 *
 * Architecture:
 *  - Fast local knowledge responder = primary
 *  - Optional Local Backend Bridge (Ollama / OpenAI-compatible)
 *  - Optional WebLLM (WebGPU)
 *  - Streaming, STT, TTS
 *  - Multi-session + Document Injection + Session Search
 *  - Proper Markdown + fenced code blocks
 *  - Optional AES-GCM Passphrase Encryption of the session store
 *  - Zero collection, no backend we control, TOLC 8 non-bypassable
 *
 * Sole stewardship: Sherif (AlphaProMega) Botros — info@Rathor.ai
 */

(function () {
  'use strict';

  // ─── DOM ──────────────────────────────────────────────────────────────────
  const chatMessages     = document.getElementById('chat-messages');
  const chatInput        = document.getElementById('chat-input');
  const sendBtn          = document.getElementById('send-btn');
  const micBtn           = document.getElementById('mic-btn');
  const docBtn           = document.getElementById('doc-btn');
  const docFileInput     = document.getElementById('doc-file-input');
  const docsBar          = document.getElementById('docs-bar');
  const searchInput      = document.getElementById('search-input');
  const newBtn           = document.getElementById('new-session-btn');
  const exportBtn        = document.getElementById('export-session-btn');
  const exportAllBtn     = document.getElementById('export-all-btn');
  const importBtn        = document.getElementById('import-session-btn');
  const importInput      = document.getElementById('import-file-input');
  const copyBtn          = document.getElementById('copy-context-btn');
  const copyBtnAlt       = document.getElementById('copy-context-btn-alt');
  const voiceSettingsBtn = document.getElementById('voice-settings-btn');
  const encryptBtn       = document.getElementById('encrypt-btn');
  const sessionSelect    = document.getElementById('session-select');
  const renameBtn        = document.getElementById('rename-session-btn');
  const deleteBtn        = document.getElementById('delete-session-btn');
  const sessionMeta      = document.getElementById('session-meta');
  const localLlmBtn      = document.getElementById('local-llm-btn');
  const localBackendBtn  = document.getElementById('local-backend-btn');
  const localLlmStatus   = document.getElementById('local-llm-status');
  const localLlmProgress = document.getElementById('local-llm-progress');
  const webllmPicker      = document.getElementById('webllm-picker');
  const webllmRows        = document.getElementById('webllm-rows');
  const webllmThirdParty  = document.getElementById('webllm-third-party');
  const webllmDownloadNote = document.getElementById('webllm-download-note');
  const webllmSizeFetchNote = document.getElementById('webllm-size-fetch-note');
  const webllmOtherNote   = document.getElementById('webllm-other-note');
  const webllmPhoneMayNotRun = document.getElementById('webllm-phone-may-not-run');
  const webllmPhoneStorage = document.getElementById('webllm-phone-storage');
  const netModeOfflineBtn = document.getElementById('net-mode-offline');
  const netModeNetworkBtn = document.getElementById('net-mode-network');
  const netConnection     = document.getElementById('net-connection');
  const netModeNote       = document.getElementById('net-mode-note');
  const netModeOfflineNote = document.getElementById('net-mode-offline-note');
  const backendSettings  = document.getElementById('backend-settings');
  const backendEndpoint  = document.getElementById('backend-endpoint');
  const backendModel     = document.getElementById('backend-model');
  const backendConnectBtn= document.getElementById('backend-connect-btn');
  const backendDisconnectBtn = document.getElementById('backend-disconnect-btn');
  const backendStatus    = document.getElementById('backend-status');
  const localServerPresetsEl = document.getElementById('local-server-presets');
  const localServerPresetNote = document.getElementById('local-server-preset-note');
  const activePathBadge  = document.getElementById('active-path-badge');
  const unlockOverlay    = document.getElementById('unlock-overlay');
  const unlockPassphrase = document.getElementById('unlock-passphrase');
  const unlockBtn        = document.getElementById('unlock-btn');
  const unlockError      = document.getElementById('unlock-error');

  // ─── State ────────────────────────────────────────────────────────────────
  const STORE_KEY = 'rathor-lattice-sessions-v2';
  const SETTINGS_KEY = 'rathor-voice-settings-v1';
  const BACKEND_KEY = 'rathor-local-backend-v1';
  const ENCRYPT_FLAG = 'rathor-lattice-encrypted-v1';

  let store = { activeId: null, sessions: {} };
  // CHAT-VOICE-CHOICE-1: read-aloud is off until the visitor turns it on.
  // readAloudChoice is 'on' or 'off' only after an explicit choice on this version; older saved
  // settings (where read-aloud defaulted to on) therefore load as off.
  const VOICE_DEFAULTS = { enabled: false, pitch: 1.0, rate: 1.0, volume: 1.0, voicePreset: 'auto', voiceName: '', readAloudChoice: '' };
  let voiceSettings = { ...VOICE_DEFAULTS };
  let cryptoKey = null;          // AES-GCM key, memory only, while this page is open
  let cryptoSalt = null;         // same PBKDF2 salt, same lifetime as cryptoKey
  let isEncrypted = false;
  let saveQueue = Promise.resolve();

  let llmEngine = null;
  let llmLoading = false;
  let llmReady = false;
  let continueSending = false;
  let llmSupported = false;
  let llmProbed = false;
  let llmModelId = 'Llama-3.2-1B-Instruct-q4f16_1-MLC';
  let llmLoadToken = 0;
  let webllmModule = null;
  let webllmPickerReady = false;
  let webllmPhonePath = false;
  let webllmShaderF16 = false;
  let webllmOptions = [];
  let webllmRowRuntime = {};
  let webllmDownloadCancelled = false;
  let llmUiState = 'idle';
  let webllmAppConfig = null;

  const WEBLLM_MODEL_KEY = 'rathor-webllm-model-v1';
  const WEBLLM_VENDOR = './vendor/web-llm/0.2.85/index.js';
  // Same-origin script cache. The name contains "webllm", so sw.js activate keeps it.
  const WEBLLM_SCRIPT_CACHE = 'webllm/script';
  const WEBLLM_SCRIPT_URL = absoluteScriptUrl(
    (document.currentScript && document.currentScript.src) || new URL('/js/chat.js', location.href).href,
    WEBLLM_VENDOR
  );
  const WEBLLM_DEFAULT_BASE = 'Llama-3.2-1B-Instruct';
  // Phone picker rows: only entries marked phoneRow (Qwen2.5-0.5B), and still at or under this cap.
  // Other Light rows stay in the curated list for desktop. A stored key stays put when the
  // phone list omits it. A saved gemma-2-2b-it choice is the exception: that row is gone.
  const PHONE_MAX_VRAM_MB = 1200;
  // Curated order. Quantization is chosen from the vendored prebuiltAppConfig.
  // q4f32_1 is used only when the WebGPU adapter lacks shader-f16.
  const WEBLLM_CURATED = [
    {
      base: 'SmolLM2-360M-Instruct',
      q4f16: 'SmolLM2-360M-Instruct-q4f16_1-MLC',
      q4f32: 'SmolLM2-360M-Instruct-q4f32_1-MLC',
      links: [{ text: 'Apache-2.0', href: 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/a10cc1512eabd3dde888204e902eca88bddb4951/README.md' }],
      smallReplyNote: true
    },
    {
      base: 'Qwen2.5-0.5B-Instruct',
      q4f16: 'Qwen2.5-0.5B-Instruct-q4f16_1-MLC',
      q4f32: 'Qwen2.5-0.5B-Instruct-q4f32_1-MLC',
      links: [{ text: 'Apache-2.0', href: 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/LICENSE' }],
      phoneRow: true
    },
    {
      base: 'Llama-3.2-1B-Instruct',
      q4f16: 'Llama-3.2-1B-Instruct-q4f16_1-MLC',
      q4f32: 'Llama-3.2-1B-Instruct-q4f32_1-MLC',
      links: [
        { text: 'Llama 3.2 Community License', href: 'https://github.com/meta-llama/llama-models/blob/8d29d93fa5700a60532e0061a02ffa89d0acd3fc/models/llama3_2/LICENSE' },
        { text: 'Acceptable Use Policy', href: 'https://github.com/meta-llama/llama-models/blob/8d29d93fa5700a60532e0061a02ffa89d0acd3fc/models/llama3_2/USE_POLICY.md' }
      ],
      builtWithLlama: true
    },
    {
      base: 'Qwen2.5-1.5B-Instruct',
      q4f16: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC',
      q4f32: 'Qwen2.5-1.5B-Instruct-q4f32_1-MLC',
      links: [{ text: 'Apache-2.0', href: 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/LICENSE' }]
    },
    {
      base: 'Llama-3.2-3B-Instruct',
      q4f16: 'Llama-3.2-3B-Instruct-q4f16_1-MLC',
      q4f32: 'Llama-3.2-3B-Instruct-q4f32_1-MLC',
      links: [
        { text: 'Llama 3.2 Community License', href: 'https://github.com/meta-llama/llama-models/blob/8d29d93fa5700a60532e0061a02ffa89d0acd3fc/models/llama3_2/LICENSE' },
        { text: 'Acceptable Use Policy', href: 'https://github.com/meta-llama/llama-models/blob/8d29d93fa5700a60532e0061a02ffa89d0acd3fc/models/llama3_2/USE_POLICY.md' }
      ],
      builtWithLlama: true
    },
    {
      base: 'Phi-3.5-mini-instruct',
      q4f16: 'Phi-3.5-mini-instruct-q4f16_1-MLC',
      q4f32: 'Phi-3.5-mini-instruct-q4f32_1-MLC',
      links: [{ text: 'MIT', href: 'https://huggingface.co/microsoft/Phi-3.5-mini-instruct/blob/2fe192450127e6a83f7441aef6e3ca586c338b77/LICENSE' }]
    },
    {
      // PICKER-STEP-1: desktop GPU row. The q4f16_1 id is in the pinned 0.2.85 prebuiltAppConfig.
      // No q4f32 fallback is listed, so the row is absent when the adapter lacks shader-f16.
      base: 'Qwen2.5-7B-Instruct',
      q4f16: 'Qwen2.5-7B-Instruct-q4f16_1-MLC',
      q4f32: null,
      links: [{ text: 'Apache-2.0', href: 'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/LICENSE' }],
      desktopLabel: 'Desktop. Not SuperGrok. Needs a real GPU.'
    }
  ];

  // PIN-MODELS-1. Weights and wasm libs are pinned to these revisions.
  // WebLLM 0.2.85 cleanModelUrl (js/vendor/web-llm/0.2.85/index.js) appends a
  // floating revision only when model has no /resolve/<rev>/ segment. These
  // records already include that segment. model_lib keeps the vendored file
  // name, including the v0_2_84/base/ directory, and replaces the git ref.
  const WEBLLM_WASM_REVISION = '146ed9cd4b4062e967b017fd2291f7106b50599f';
  const WEBLLM_HF_REVISIONS = {
    'SmolLM2-360M-Instruct-q4f16_1-MLC': '3a622fd89e0216e8bb10c410c007c786baa8a033',
    'SmolLM2-360M-Instruct-q4f32_1-MLC': '1e6b2ca3684e2bc8a6d39eb36e8d6cd51eb12bda',
    'Qwen2.5-0.5B-Instruct-q4f16_1-MLC': '32ff081fe7e4dfe4ffb167b94c66fdf11e02b8ad',
    'Qwen2.5-0.5B-Instruct-q4f32_1-MLC': '8e6ec5f417c7d0e1414703ef619b8a24686e3ab0',
    'Llama-3.2-1B-Instruct-q4f16_1-MLC': '2a37b0a5ecb622d51ddc2fac74de0b95872affd7',
    'Llama-3.2-1B-Instruct-q4f32_1-MLC': 'a949835e0f9a65335bd834db02a44cf8fae34020',
    'Qwen2.5-1.5B-Instruct-q4f16_1-MLC': '9bd564b064631febf14deadcac492efb761d60c3',
    'Qwen2.5-1.5B-Instruct-q4f32_1-MLC': 'a822ee410075710c9673005eafa017b90136b85d',
    'Llama-3.2-3B-Instruct-q4f16_1-MLC': '1e80abf71e3d17cd564e2d2b63caa15cb226018e',
    'Llama-3.2-3B-Instruct-q4f32_1-MLC': '6083cfdaaf08d2dd4872d7f5b87fb0242aa7d75c',
    'Phi-3.5-mini-instruct-q4f16_1-MLC': '206a7da25b5efbef7b50502993367fcb05183a1d',
    'Phi-3.5-mini-instruct-q4f32_1-MLC': '44ec9d969b381a490f4ea7424f16af7df47c2d7a',
    'Qwen2.5-7B-Instruct-q4f16_1-MLC': '691c5f2512745eeae9607266e7df43e67339f403'
  };

  /* pin-models-1-pure */
  function copyModelRecord(rec) {
    var copy = {};
    Object.keys(rec || {}).forEach(function (key) {
      copy[key] = rec[key];
    });
    if (rec && rec.overrides) {
      var overrides = {};
      Object.keys(rec.overrides).forEach(function (key) {
        overrides[key] = rec.overrides[key];
      });
      copy.overrides = overrides;
    }
    if (rec && rec.required_features && rec.required_features.slice) {
      copy.required_features = rec.required_features.slice();
    }
    return copy;
  }

  function pinWasmLibUrl(modelLib) {
    var url = String(modelLib || '');
    var marker = '/binary-mlc-llm-libs/';
    var at = url.indexOf(marker);
    if (at === -1) return url;
    var rest = url.slice(at + marker.length);
    var slash = rest.indexOf('/');
    if (slash < 1) return url;
    return url.slice(0, at + marker.length) + WEBLLM_WASM_REVISION + rest.slice(slash);
  }

  function pinModelRecord(rec) {
    var copy = copyModelRecord(rec);
    var sha = WEBLLM_HF_REVISIONS[copy.model_id];
    if (sha) {
      copy.model = 'https://huggingface.co/mlc-ai/' + copy.model_id + '/resolve/' + sha + '/';
    }
    if (copy.model_lib) copy.model_lib = pinWasmLibUrl(copy.model_lib);
    return copy;
  }

  function curatedWebllmAppConfig(module) {
    var source = (module && module.prebuiltAppConfig) || {};
    var list = source.model_list || [];
    var byId = {};
    list.forEach(function (rec) {
      if (rec && rec.model_id) byId[rec.model_id] = rec;
    });
    var modelList = [];
    WEBLLM_CURATED.forEach(function (entry) {
      [entry.q4f16, entry.q4f32].forEach(function (id) {
        if (!id || !byId[id]) return;
        modelList.push(pinModelRecord(byId[id]));
      });
    });
    var config = { model_list: modelList };
    if (source.cacheBackend !== undefined) config.cacheBackend = source.cacheBackend;
    return config;
  }
  /* pin-models-1-pure-end */

  function ensureWebllmAppConfig(module) {
    var source = module || webllmModule;
    if (!webllmAppConfig && source) webllmAppConfig = curatedWebllmAppConfig(source);
    return webllmAppConfig;
  }

  let backendEnabled = false;
  let backendConfig = { endpoint: 'http://localhost:11434/v1', model: 'llama3.2' };

  let injectedDocs = [];
  let recognition = null;
  let isListening = false;

  // Quoted from wrappers/system-prompt.txt — same sentences. Live prompt is the employ constitution.
  const SYSTEM_PROMPT = `You are sitting under the Rathor.ai employ loop (workspace 14.15.6).

You are the optional model, not the lattice. The lattice is the Mercy-Checks. You are the sampler.

Standing test: TOLC 8 — Truth, Order, Love, Compassion (zero-harm), Service, Abundance, Joy, Cosmic Harmony.

PATSAGi Councils are architecture for deliberation in the monorepo — not a warranty that every answer is automatically correct.

Layer 0 is an admission shell, not sampler weights.

Outputs are drafts. A human reviews them before filing, sale, or public claims.

inspect ≠ METR. Combined AGSi stays SURMISE.

Do not invent METR numbers, certifications, or a finished MMO. Powrush-MMO is a separate repo.

Contact: info@Rathor.ai
License: AG-SML v1.2 (non-revenue personal / research). Organizations license.`;

  var CHAT_LANG_NAMES = {
    en: 'English', ar: 'العربية', es: 'Español', fr: 'Français',
    nl: 'Nederlands', de: 'Deutsch', zh: '简体中文', ja: '日本語',
    pt: 'Português', ru: 'Русский', hi: 'हिन्दी', it: 'Italiano',
    ko: '한국어', uk: 'Українська', pl: 'Polski', tr: 'Türkçe',
    vi: 'Tiếng Việt', id: 'Bahasa Indonesia', sv: 'Svenska', th: 'ไทย',
    el: 'Ελληνικά', fa: 'فارسی', he: 'עברית'
  };

  function chatLang() {
    try { return localStorage.getItem('rathor-lang') || ''; } catch (e) { return ''; }
  }

  function chatStr(key) {
    var lang = chatLang() || 'en';
    var packs = (typeof window !== 'undefined' && window.translations) || {};
    var pack = packs[lang] || packs.en || {};
    var en = packs.en || {};
    var val = pack[key];
    if (val != null && String(val).trim() !== '') return String(val);
    val = en[key];
    if (val != null && String(val).trim() !== '') return String(val);
    return '';
  }

  function chatLabel(key, fallback) {
    var val = chatStr(key);
    return val || fallback;
  }

  function replyInClause() {
    var lang = chatLang();
    if (!lang) return '';
    var name = CHAT_LANG_NAMES[lang] || lang;
    return 'Reply in ' + name + '.';
  }

  function systemPreamble() {
    var line = replyInClause();
    if (!line) return SYSTEM_PROMPT;
    return SYSTEM_PROMPT.replace(/\s*$/, '') + '\n\n' + line + '\n';
  }

  function applyChatSurfaceDir() {
    var sample = chatStr('chatSpeak') || chatStr('chatReplyHello');
    var decided = (typeof window.rtChatSurfaceDir === 'function')
      ? window.rtChatSurfaceDir(sample, chatLang() || 'en')
      : { dir: 'ltr', lang: 'en' };
    [chatMessages, chatInput].forEach(function (el) {
      if (!el) return;
      el.setAttribute('dir', decided.dir);
      el.setAttribute('lang', decided.lang);
    });
    var family = document.getElementById('rt-family-nav');
    if (family) family.setAttribute('dir', 'ltr');
    var tabs = document.getElementById('lang-selector');
    if (tabs) tabs.setAttribute('dir', 'ltr');
  }

  const LOCAL_KNOWLEDGE = [
    { q: /hello|hi|hey|greetings|salam|hola|bonjour|hallo|ciao|namaste/i, k: 'chatReplyHello' },
    { q: /who are you|what is ra-?thor|what is rathor|introduce yourself/i, k: 'chatReplyWho' },
    { q: /\b(?:tolc\s?8?|mercy[- ]?check(?:s|ing|ed)?|mercy[- ]?ways?|mercy[- ]?gates?|gates?|ethics|guardrails)\b/i, k: 'chatReplyTolc' },
    { q: /privacy|data|track|collect|login|account|encrypt|passphrase|lock/i, k: 'chatReplyPrivacy' },
    { q: /offline|network|internet|api|server|cloud/i, k: 'chatReplyOffline' },
    { q: /local llm|webllm|on-?device|enable llm|load model|android|phone|mobile/i, k: 'chatReplyLocal' },
    { q: /ollama|local server|backend|localhost|lm studio|localai/i, k: 'chatReplyOllama' },
    { q: /document|upload|inject|file|context injection|rag/i, k: 'chatReplyDoc' },
    { q: /search|find message|look for/i, k: 'chatReplySearch' },
    { q: /license|commercial|agsml|pay|cost|pricing|free/i, k: 'chatReplyLicense' },
    { q: /powrush|mmo|agsi|demonstration|whitepaper/i, k: 'chatReplyPowrush' },
    { q: /copy|clipboard|bridge|export|share with|paste into|other llm|claude|gemini|chatgpt|grok/i, k: 'chatReplyCopy' },
    { q: /help|commands|what can you|features|how to use/i, k: 'chatReplyHelp' },
    { q: /thank|thanks|appreciate|grateful/i, k: 'chatReplyThanks' },
    { q: /bye|goodbye|see you|farewell|exit/i, k: 'chatReplyBye' }
  ];

  // ─── Crypto helpers (Web Crypto only) ─────────────────────────────────────
  /* chat-encrypt-pure */
  function bufToBase64(buf) {
    return btoa(String.fromCharCode(...new Uint8Array(buf)));
  }
  function base64ToBuf(b64) {
    return Uint8Array.from(atob(b64), c => c.charCodeAt(0));
  }

  async function deriveKey(passphrase, salt) {
    const enc = new TextEncoder();
    const keyMaterial = await crypto.subtle.importKey(
      'raw', enc.encode(passphrase), 'PBKDF2', false, ['deriveKey']
    );
    return crypto.subtle.deriveKey(
      { name: 'PBKDF2', salt, iterations: 100000, hash: 'SHA-256' },
      keyMaterial,
      { name: 'AES-GCM', length: 256 },
      false,
      ['encrypt', 'decrypt']
    );
  }

  async function encryptStore(passphrase, dataObj) {
    const salt = crypto.getRandomValues(new Uint8Array(16));
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const key = await deriveKey(passphrase, salt);
    const encoded = new TextEncoder().encode(JSON.stringify(dataObj));
    const ciphertext = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, encoded);
    return {
      encrypted: true,
      version: 1,
      salt: bufToBase64(salt),
      iv: bufToBase64(iv),
      data: bufToBase64(ciphertext)
    };
  }

  async function decryptStore(passphrase, envelope) {
    const salt = base64ToBuf(envelope.salt);
    const iv = base64ToBuf(envelope.iv);
    const data = base64ToBuf(envelope.data);
    const key = await deriveKey(passphrase, salt);
    const decrypted = await crypto.subtle.decrypt({ name: 'AES-GCM', iv }, key, data);
    return JSON.parse(new TextDecoder().decode(decrypted));
  }

  function encryptionFlagValue() {
    return '1';
  }

  // Held key + the same salt. Fresh 12-byte IV. version 1.
  async function sealStore(key, salt, dataObj) {
    const iv = crypto.getRandomValues(new Uint8Array(12));
    const encoded = new TextEncoder().encode(JSON.stringify(dataObj));
    const ciphertext = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, key, encoded);
    return {
      encrypted: true,
      version: 1,
      salt: bufToBase64(salt),
      iv: bufToBase64(iv),
      data: bufToBase64(ciphertext)
    };
  }

  async function beginPassphraseLock(passphrase, dataObj) {
    const salt = crypto.getRandomValues(new Uint8Array(16));
    const key = await deriveKey(passphrase, salt);
    const envelope = await sealStore(key, salt, dataObj);
    return {
      envelope: envelope,
      body: JSON.stringify(envelope),
      flag: encryptionFlagValue(),
      isEncrypted: true,
      cryptoKey: key,
      cryptoSalt: salt
    };
  }

  async function openLockedEnvelope(passphrase, envelope) {
    const salt = base64ToBuf(envelope.salt);
    const iv = base64ToBuf(envelope.iv);
    const data = base64ToBuf(envelope.data);
    const key = await deriveKey(passphrase, salt);
    const decrypted = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: iv }, key, data);
    const opened = JSON.parse(new TextDecoder().decode(decrypted));
    return {
      store: opened,
      isEncrypted: true,
      cryptoKey: key,
      cryptoSalt: salt
    };
  }

  async function payloadForSave(lock, storeObj) {
    if (lock && lock.isEncrypted) {
      if (!lock.cryptoKey || !lock.cryptoSalt) {
        return { refused: true, plaintext: false, body: null, envelope: null };
      }
      const envelope = await sealStore(lock.cryptoKey, lock.cryptoSalt, storeObj);
      return { refused: false, plaintext: false, body: JSON.stringify(envelope), envelope: envelope };
    }
    return { refused: false, plaintext: true, body: JSON.stringify(storeObj), envelope: null };
  }

  function plaintextDespiteFlag(flagRaw, storeRaw) {
    if (flagRaw !== encryptionFlagValue()) return false;
    if (!storeRaw) return false;
    try {
      const parsed = JSON.parse(storeRaw);
      if (parsed && parsed.encrypted === true) return false;
      return !!(parsed && parsed.sessions);
    } catch (e) {
      return false;
    }
  }

  function refuseSaveOverEnvelope(lock, storedRaw) {
    if (lock && lock.cryptoKey) return false;
    if (!storedRaw) return false;
    try {
      const parsed = JSON.parse(storedRaw);
      return !!(parsed && parsed.encrypted === true);
    } catch (e) {
      return false;
    }
  }

  function flagAfterUnlock(flagRaw) {
    return flagRaw === encryptionFlagValue() ? flagRaw : encryptionFlagValue();
  }
  /* chat-encrypt-pure-end */

  // ─── Store load / save with encryption support ────────────────────────────
  function isStoreEncrypted() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (!raw) return false;
      const parsed = JSON.parse(raw);
      return !!(parsed && parsed.encrypted === true);
    } catch (e) { return false; }
  }

  async function loadStore(passphrase = null) {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (!raw) {
        createDefaultSession();
        return true;
      }
      const parsed = JSON.parse(raw);

      if (parsed && parsed.encrypted === true) {
        if (!passphrase) return false; // needs unlock
        try {
          const opened = await openLockedEnvelope(passphrase, parsed);
          store = opened.store;
          cryptoKey = opened.cryptoKey;
          cryptoSalt = opened.cryptoSalt;
          isEncrypted = opened.isEncrypted === true;
          return true;
        } catch (err) {
          console.warn('[Ra-Thor] decrypt failed', err);
          return false;
        }
      }

      // Plain store. A lock flag alone is not the passphrase, so this stays plaintext.
      if (parsed && parsed.sessions) {
        store = parsed;
        isEncrypted = false;
        cryptoKey = null;
        cryptoSalt = null;
      }
    } catch (e) {
      console.warn('[Ra-Thor] loadStore error', e);
    }

    if (!store.activeId || !store.sessions[store.activeId]) {
      createDefaultSession();
    }
    return true;
  }

  function createDefaultSession() {
    const id = uid();
    store = {
      activeId: id,
      sessions: {
        [id]: { id, name: 'Session 1', created: Date.now(), updated: Date.now(), history: [] }
      }
    };
  }

  function saveStore() {
    saveQueue = saveQueue.then(persistStoreBody, persistStoreBody);
  }

  async function persistStoreBody() {
    try {
      var storedRaw = null;
      try { storedRaw = localStorage.getItem(STORE_KEY); } catch (e) { storedRaw = null; }
      if (refuseSaveOverEnvelope({ cryptoKey: cryptoKey }, storedRaw)) {
        console.warn('[Ra-Thor] refusing plaintext save while encryption is on');
        return;
      }
      const result = await payloadForSave(
        { isEncrypted: isEncrypted, cryptoKey: cryptoKey, cryptoSalt: cryptoSalt },
        store
      );
      if (!result || result.refused || result.body == null) {
        console.warn('[Ra-Thor] refusing plaintext save while encryption is on');
        return;
      }
      localStorage.setItem(STORE_KEY, result.body);
    } catch (e) {
      console.warn('[Ra-Thor] localStorage write failed', e);
    }
  }

  // The held key and salt stay in memory for this page. Every save while the
  // lock is on writes a new version:1 envelope (same salt, fresh IV).
  // Plaintext is written only when the lock is off. This card has no turn-off control.

  function updateEncryptIndicator() {
    const on = isEncrypted === true;
    const badge = document.getElementById('encrypt-status');
    if (badge) badge.classList.toggle('hidden', !on);
    if (encryptBtn) {
      encryptBtn.classList.toggle('encrypted', on);
      const label = encryptBtn.querySelector('.ctrl-label');
      if (label) label.textContent = on ? 'Locked' : 'Lock';
      encryptBtn.setAttribute('aria-pressed', on ? 'true' : 'false');
    }
  }

  async function enableEncryption() {
    if (isEncrypted && cryptoKey) {
      addNotice('Your sessions are already locked with your passphrase. ⚡️');
      updateEncryptIndicator();
      return;
    }
    if (isEncrypted && !cryptoKey) return;
    const pass = prompt('Choose a strong passphrase to encrypt all sessions.\n\nWARNING: If you forget this passphrase the data cannot be recovered.');
    if (!pass || pass.length < 6) {
      addNotice('Encryption cancelled or passphrase too short (min 6 characters).');
      return;
    }
    const confirmPass = prompt('Confirm passphrase:');
    if (pass !== confirmPass) {
      addNotice('Passphrases did not match. Encryption cancelled.');
      return;
    }

    try {
      const begun = await beginPassphraseLock(pass, store);
      var storedRaw = null;
      try { storedRaw = localStorage.getItem(STORE_KEY); } catch (e) { storedRaw = null; }
      if (refuseSaveOverEnvelope({ cryptoKey: cryptoKey }, storedRaw)) {
        console.warn('[Ra-Thor] refusing plaintext save while encryption is on');
        return;
      }
      cryptoKey = begun.cryptoKey;
      cryptoSalt = begun.cryptoSalt;
      isEncrypted = begun.isEncrypted === true;
      localStorage.setItem(STORE_KEY, begun.body);
      localStorage.setItem(ENCRYPT_FLAG, begun.flag);
      updateEncryptIndicator();
      addMessage('Session store is now encrypted with your passphrase. ⚡️ On the next page load you will be asked to unlock it.\n\nRemember: forgetting the passphrase makes the data unrecoverable.', 'rathor');
    } catch (err) {
      console.error('[Ra-Thor encrypt]', err);
      if (!isEncrypted) {
        addMessage('Encryption failed. Your current sessions remain unencrypted.', 'rathor');
      }
    }
  }

  async function tryUnlock() {
    const pass = unlockPassphrase ? unlockPassphrase.value : '';
    if (!pass) return;

    const success = await loadStore(pass);
    if (success) {
      try {
        var heldFlag = localStorage.getItem(ENCRYPT_FLAG);
        var nextFlag = flagAfterUnlock(heldFlag);
        if (heldFlag !== nextFlag) localStorage.setItem(ENCRYPT_FLAG, nextFlag);
      } catch (e) {}
      if (unlockOverlay) unlockOverlay.classList.remove('active');
      if (unlockError) unlockError.classList.add('hidden');
      setLockedAppInert(false);
      refreshSessionSelect();
      renderHistory();
      postLoadInit();
      updateEncryptIndicator();
      addNotice('Lattice unlocked. ⚡️ Sessions are available for this browser session.');
    } else {
      if (unlockError) unlockError.classList.remove('hidden');
    }
  }

  function warnIfPlaintextUnderFlag() {
    var flagRaw = null;
    var storeRaw = null;
    try { flagRaw = localStorage.getItem(ENCRYPT_FLAG); } catch (e) { flagRaw = null; }
    try { storeRaw = localStorage.getItem(STORE_KEY); } catch (e) { storeRaw = null; }
    if (!plaintextDespiteFlag(flagRaw, storeRaw)) return;
    addMessage(chatLabel('chatEncryptPlainNotice', 'Your saved chats are not encrypted right now. Set your passphrase again to lock them.'), 'rathor', false);
  }

  // ─── Utilities ────────────────────────────────────────────────────────────
  function uid() {
    return 's_' + Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  }

  function activeSession() { return store.sessions[store.activeId]; }
  function getHistory() { return activeSession()?.history || []; }
  function setHistory(hist) {
    const s = activeSession();
    if (!s) return;
    s.history = hist;
    s.updated = Date.now();
    saveStore();
  }

  function loadSettings() {
    try {
      const raw = localStorage.getItem(SETTINGS_KEY);
      if (raw) {
        const saved = JSON.parse(raw);
        if (saved && typeof saved === 'object') voiceSettings = { ...VOICE_DEFAULTS, ...saved };
      }
    } catch (e) {}
    normalizeVoiceSettings();
    if (voiceSettings.readAloudChoice === 'on') voiceSettings.enabled = true;
    else if (voiceSettings.readAloudChoice === 'off') voiceSettings.enabled = false;
    else { voiceSettings.enabled = false; voiceSettings.readAloudChoice = ''; }
    try {
      const raw = localStorage.getItem(BACKEND_KEY);
      if (raw) backendConfig = { ...backendConfig, ...JSON.parse(raw) };
      if (backendEndpoint) backendEndpoint.value = backendConfig.endpoint || 'http://localhost:11434/v1';
      if (backendModel) backendModel.value = backendConfig.model || 'llama3.2';
    } catch (e) {}
  }
  function saveSettings() {
    try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(voiceSettings)); } catch (e) {}
  }
  function saveBackendConfig() {
    try {
      backendConfig.endpoint = (backendEndpoint?.value || 'http://localhost:11434/v1').trim();
      backendConfig.model = (backendModel?.value || 'llama3.2').trim();
      localStorage.setItem(BACKEND_KEY, JSON.stringify(backendConfig));
    } catch (e) {}
  }

  // ─── Voice presets ────────────────────────────────────────────────────────
  const VOICE_PRESETS = ['auto', 'en-gb-male', 'en-gb-female'];
  const BRITISH_MALE_TUNING = { rate: 0.94, pitch: 0.92 };
  const BRITISH_MALE_ORDER = ['Google UK English Male', 'Ryan', 'Arthur', 'Daniel', 'George'];
  const BRITISH_FEMALE_ORDER = ['Google UK English Female', 'Sonia', 'Libby', 'Kate', 'Martha', 'Serena'];
  const FEMALE_HINTS = ['female', 'sonia', 'libby', 'kate', 'martha', 'serena', 'hazel', 'susan', 'victoria', 'fiona', 'stephanie', 'emma', 'amy'];
  const MALE_HINTS = ['male', 'ryan', 'arthur', 'daniel', 'george', 'oliver', 'thomas', 'james'];
  const VOICE_TEST_LINE = 'Hello, this is RahThor dot A-I. Voice check complete.';

  function normalizeVoiceSettings() {
    if (VOICE_PRESETS.indexOf(voiceSettings.voicePreset) === -1) voiceSettings.voicePreset = 'auto';
    if (typeof voiceSettings.voiceName !== 'string') voiceSettings.voiceName = '';
    ['pitch', 'rate', 'volume'].forEach(k => {
      const n = parseFloat(voiceSettings[k]);
      voiceSettings[k] = isFinite(n) ? n : 1.0;
    });
  }

  function listVoices() {
    try { return (window.speechSynthesis && window.speechSynthesis.getVoices()) || []; } catch (e) { return []; }
  }
  function isBritish(v) { return /^en[-_]GB/i.test(v.lang || ''); }
  function nameHas(v, word) {
    const esc = word.replace(/[*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp('(^|[^a-z])' + esc + '([^a-z]|$)', 'i').test(v.name || '');
  }
  function guessGender(v) {
    const n = v.name || '';
    if (/female/i.test(n)) return 'female';
    if (/male/i.test(n)) return 'male';
    if (FEMALE_HINTS.some(h => nameHas(v, h))) return 'female';
    if (MALE_HINTS.some(h => nameHas(v, h))) return 'male';
    return '';
  }
  function bestEnglishVoice(voices) {
    return voices.find(v => (v.lang || '').startsWith('en') && (v.name.includes('Google') || v.name.includes('Natural') || v.name.includes('Premium')))
        || voices.find(v => (v.lang || '').startsWith('en'));
  }
  function pickBritishVoice(voices, gender) {
    const order = gender === 'male' ? BRITISH_MALE_ORDER : BRITISH_FEMALE_ORDER;
    const other = gender === 'male' ? 'female' : 'male';
    const british = voices.filter(isBritish);
    for (const wanted of order) {
      const hit = british.find(v => nameHas(v, wanted) && guessGender(v) !== other);
      if (hit) return hit;
    }
    return british.find(v => guessGender(v) === gender)
        || british.find(v => guessGender(v) === '')
        || null;
  }

  // Resolve which voice to use. override lets the Test button preview unsaved UI choices.
  function resolveVoice(override) {
    const voices = listVoices();
    const preset = (override && override.voicePreset) || voiceSettings.voicePreset || 'auto';
    const voiceName = override ? (override.voiceName || '') : (voiceSettings.voiceName || '');
    let voice = null;
    let wantBritish = false;
    if (voiceName) voice = voices.find(v => v.name === voiceName) || null;
    if (!voice && (preset === 'en-gb-male' || preset === 'en-gb-female')) {
      wantBritish = true;
      voice = pickBritishVoice(voices, preset === 'en-gb-male' ? 'male' : 'female') || bestEnglishVoice(voices) || null;
    }
    if (!voice && !wantBritish) voice = bestEnglishVoice(voices) || null;
    const namedFound = !!(voiceName && voices.some(v => v.name === voiceName));
    const british = namedFound ? isBritish(voice) : (wantBritish || !!(voice && isBritish(voice)));
    const lang = british ? 'en-GB' : ((voice && voice.lang) || document.documentElement.lang || 'en-US');
    return { voice, lang };
  }

  function populateVoiceList() {
    const sel = document.getElementById('voice-name');
    if (!sel) return;
    const current = sel.dataset.filled === '1' ? sel.value : (voiceSettings.voiceName || '');
    sel.dataset.filled = '1';
    const voices = listVoices().slice().sort((a, b) => {
      const ae = (a.lang || '').startsWith('en') ? 0 : 1;
      const be = (b.lang || '').startsWith('en') ? 0 : 1;
      return ae - be || (a.lang || '').localeCompare(b.lang || '') || (a.name || '').localeCompare(b.name || '');
    });
    sel.innerHTML = '';
    const def = document.createElement('option');
    def.value = '';
    def.textContent = 'Use preset';
    sel.appendChild(def);
    const seen = new Set();
    voices.forEach(v => {
      if (!v.name || seen.has(v.name)) return;
      seen.add(v.name);
      const opt = document.createElement('option');
      opt.value = v.name;
      opt.textContent = v.name + ' (' + v.lang + ')';
      sel.appendChild(opt);
    });
    if (current && !seen.has(current)) {
      const opt = document.createElement('option');
      opt.value = current;
      opt.textContent = current + ' (not available on this device)';
      sel.appendChild(opt);
    }
    sel.value = current;
  }

  // Device voices often arrive late on mobile Chrome, Safari and Android WebViews.
  if (window.speechSynthesis && typeof window.speechSynthesis.addEventListener === 'function') {
    window.speechSynthesis.addEventListener('voiceschanged', populateVoiceList);
  }
  [200, 800, 2000].forEach(ms => setTimeout(populateVoiceList, ms));

  function speakWithSettings(text, override) {
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const src = override || voiceSettings;
    utter.pitch = src.pitch;
    utter.rate = src.rate;
    utter.volume = src.volume;
    const chosen = resolveVoice(override);
    utter.lang = chosen.lang;
    if (chosen.voice) utter.voice = chosen.voice;
    window.speechSynthesis.speak(utter);
  }

  function speak(text) {
    if (!voiceSettings.enabled || !window.speechSynthesis) return;
    speakWithSettings(text);
  }

  /* chat-render-pure */
  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function chatSafeLink(label, href) {
    var raw = String(href)
      .replace(/&amp;/g, '&')
      .replace(/&lt;/g, '<')
      .replace(/&gt;/g, '>')
      .replace(/&quot;/g, '"')
      .replace(/&#39;/g, "'");
    if (/[\u0000-\u0020]/.test(raw)) return null;
    var scheme = /^([a-zA-Z][a-zA-Z0-9+.-]*):/.exec(raw);
    if (!scheme) return null;
    var name = scheme[1].toLowerCase();
    if (name !== 'http' && name !== 'https') return null;
    if (!/^https?:\/\//i.test(raw)) return null;
    return '<a href="' + href + '" target="_blank" rel="noopener noreferrer">' + label + '</a>';
  }

  function renderText(text) {
    if (!text) return '';
    // Escape first so later markup is only what this function inserts.
    let html = escapeHtml(text);

    html = html.replace(/```(\w*)\n([\s\S]*?)```/g, function (_, lang, code) {
      const language = lang ? ` data-lang="${lang}"` : '';
      return `<pre${language}><code>${code.trim()}</code></pre>`;
    });
    html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
    html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
    html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
    html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
    html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
    html = html.replace(/^[-*] (.+)$/gm, '<li>$1</li>');
    html = html.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
    html = html.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, function (_, label, href) {
      var link = chatSafeLink(label, href);
      return link || ('[' + label + '](' + href + ')');
    });
    html = html.replace(/\n/g, '<br>');
    html = html.replace(/<pre([^>]*)>([\s\S]*?)<\/pre>/g, function (_, attrs, content) {
      return `<pre${attrs}>${content.replace(/<br>/g, '\n')}</pre>`;
    });
    return html;
  }
  /* chat-render-pure-end */

  function relativeTime(ts) {
    if (!ts) return '';
    const diff = Date.now() - ts;
    if (diff < 60000) return 'just now';
    if (diff < 3600000) return Math.floor(diff / 60000) + 'm ago';
    if (diff < 86400000) return Math.floor(diff / 3600000) + 'h ago';
    return new Date(ts).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
  }

  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    const ta = document.createElement('textarea');
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); } catch (e) {}
    document.body.removeChild(ta);
    return Promise.resolve();
  }

  function updatePathBadge() {
    if (!activePathBadge) return;
    activePathBadge.classList.remove('active-backend', 'active-webllm');
    if (backendEnabled) {
      activePathBadge.textContent = chatStr('chatPathServer');
      activePathBadge.classList.add('active-backend');
    } else if (llmReady) {
      activePathBadge.textContent = 'WebLLM';
      activePathBadge.classList.add('active-webllm');
    } else {
      activePathBadge.textContent = chatStr('chatPathFast');
    }
  }

  // ─── Document Injection ───────────────────────────────────────────────────
  function renderDocsBar() {
    if (!docsBar) return;
    if (injectedDocs.length === 0) {
      docsBar.classList.add('hidden');
      docsBar.innerHTML = '';
      return;
    }
    docsBar.classList.remove('hidden');
    docsBar.innerHTML = injectedDocs.map(d => {
      const name = escapeHtml(d.name);
      const id = escapeHtml(d.id);
      return `<span class="doc-chip" data-id="${id}">
         <i class="fa-solid fa-file-lines"></i> ${name}
         <button class="doc-remove" data-id="${id}" title="Remove" style="background:none;border:none;color:inherit;cursor:pointer;padding:0 2px;">×</button>
       </span>`;
    }).join('');

    docsBar.querySelectorAll('.doc-remove').forEach(btn => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        const id = btn.getAttribute('data-id');
        injectedDocs = injectedDocs.filter(d => d.id !== id);
        renderDocsBar();
      });
    });
  }

  function handleDocumentUpload(file) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const content = e.target.result;
      if (!content || content.length > 120000) {
        addNotice('Document too large or empty (max ~120k characters for safety).');
        return;
      }
      const id = 'doc_' + Date.now().toString(36);
      injectedDocs.push({ id, name: file.name, content });
      renderDocsBar();
      addNotice(`Document “${file.name}” injected into context. ⚡️ It will be included in Local Server / WebLLM / Copy Context calls.`);
    };
    reader.readAsText(file);
  }

  function getDocumentContext() {
    if (injectedDocs.length === 0) return '';
    return '\n\n--- Injected Documents ---\n' +
      injectedDocs.map(d => `### ${d.name}\n${d.content}`).join('\n\n') +
      '\n--- End Documents ---\n';
  }

  // A phone user agent stays on the desktop block unless requestAdapter returns an adapter.
  async function detectLocalLlmSupport() {
    if (!navigator.gpu) return { supported: false, reason: 'WebGPU not available in this browser' };
    const ua = navigator.userAgent || '';
    if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) {
      var adapter = null;
      try {
        adapter = await navigator.gpu.requestAdapter();
      } catch (e) {
        adapter = null;
      }
      if (!adapter) {
        return { supported: false, reason: 'Local LLM currently works best on desktop.' };
      }
      return { supported: true, reason: null, phone: true };
    }
    return { supported: true, reason: null };
  }

  // ─── Message rendering ────────────────────────────────────────────────────
  function addMessage(text, sender = 'rathor', persist = true, ts = null, isStreaming = false, extra = null) {
    if (!chatMessages) return null;

    const timestamp = ts || Date.now();
    const msgDiv = document.createElement('div');
    msgDiv.classList.add('message', sender);
    msgDiv.rawText = text;
    if (isStreaming) msgDiv.classList.add('streaming');

    const textDiv = document.createElement('div');
    textDiv.classList.add('message-text');
    textDiv.dir = 'auto';
    textDiv.innerHTML = renderText(text);

    const meta = document.createElement('div');
    meta.className = 'message-meta';
    meta.innerHTML = `
      <span class="msg-time">${escapeHtml(relativeTime(timestamp))}</span>
      <button class="msg-copy" title="Copy message" aria-label="Copy message">
        <i class="fa-regular fa-copy"></i>
      </button>
    `;

    meta.querySelector('.msg-copy').addEventListener('click', (e) => {
      e.stopPropagation();
      const btn = e.currentTarget;
      const currentText = msgDiv.rawText != null ? String(msgDiv.rawText) : '';
      copyText(currentText).then(() => {
        btn.innerHTML = '<i class="fa-solid fa-check"></i>';
        setTimeout(() => { btn.innerHTML = '<i class="fa-regular fa-copy"></i>'; }, 1200);
      });
    });

    msgDiv.appendChild(textDiv);
    msgDiv.appendChild(meta);
    chatMessages.appendChild(msgDiv);
    chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'smooth' });

    if (persist && !isStreaming) {
      const hist = getHistory();
      var entry = { role: sender, text: text, ts: timestamp };
      if (extra && extra.notice) entry.notice = true;
      if (extra && extra.finishReason != null) {
        var marked = turnWithFinish(text, extra.finishReason);
        if (marked.cutOff) entry.cutOff = true;
      }
      if (extra && extra.cutOff) entry.cutOff = true;
      hist.push(entry);
      setHistory(hist);
      updateSessionMeta();
    }

    if (msgDiv && extra && (extra.cutOff || extra.finishReason === 'length')) appendCutOffLine(msgDiv);

    if (sender === 'rathor' && persist && voiceSettings.enabled && !isStreaming) {
      setTimeout(() => speak(text.replace(/\n/g, ' ')), 180);
    }

    return { msgDiv, textDiv };
  }

  function addNotice(text) {
    return addMessage(text, 'rathor', true, null, false, { notice: true });
  }

  function appendCutOffLine(msgDiv) {
    if (!msgDiv || msgDiv.querySelector('.reply-cut-off')) return;
    var line = document.createElement('p');
    line.className = 'reply-cut-off';
    line.textContent = chatLabel('chatReplyCutOff', 'Reply stopped at the length limit.');
    msgDiv.appendChild(line);
  }

  function removeContinueControls() {
    if (!chatMessages) return;
    var nodes = chatMessages.querySelectorAll('.reply-continue, .reply-continue-consent');
    for (var i = 0; i < nodes.length; i++) nodes[i].remove();
  }

  function attachContinueButton(msgDiv) {
    if (!msgDiv || msgDiv.querySelector('.reply-continue')) return;
    removeContinueControls();
    var btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'reply-continue';
    btn.textContent = chatLabel('chatReplyContinue', 'Continue this reply');
    msgDiv.appendChild(btn);
  }

  function finalizeStreamingMessage(msgDiv, textDiv, finalText, finishReason) {
    if (!msgDiv || !textDiv) return;
    msgDiv.classList.remove('streaming');
    msgDiv.rawText = finalText;
    textDiv.innerHTML = renderText(finalText);
    const hist = getHistory();
    var entry = turnWithFinish(finalText, finishReason);
    entry.ts = Date.now();
    hist.push(entry);
    setHistory(hist);
    updateSessionMeta();
    if (entry.cutOff) {
      appendCutOffLine(msgDiv);
      attachContinueButton(msgDiv);
    } else {
      removeContinueControls();
    }
    if (voiceSettings.enabled) {
      setTimeout(() => speak(finalText.replace(/\n/g, ' ')), 120);
    }
  }

  function renderHistory(filter = '') {
    if (!chatMessages) return;
    chatMessages.innerHTML = '';
    const hist = getHistory();
    const q = (filter || '').trim().toLowerCase();

    if (hist.length === 0) {
      addMessage(chatStr('chatReplyEmpty'), 'rathor', false);
      updateSessionMeta();
      return;
    }

    let shown = 0;
    var trail = q ? null : trailingCutOff(hist);
    hist.forEach(m => {
      if (!q || (m.text || '').toLowerCase().includes(q)) {
        var rendered = addMessage(m.text, m.role, false, m.ts);
        if (rendered && m.cutOff) appendCutOffLine(rendered.msgDiv);
        if (rendered && trail && m === trail) attachContinueButton(rendered.msgDiv);
        shown++;
      }
    });

    if (q && shown === 0) {
      const empty = document.createElement('div');
      empty.className = 'text-center text-white/40 text-sm py-4';
      empty.textContent = 'No messages match your search.';
      chatMessages.appendChild(empty);
    }
    updateSessionMeta();
  }

  function updateSessionMeta() {
    if (!sessionMeta) return;
    const s = activeSession();
    if (!s) { sessionMeta.textContent = ''; return; }
    const count = (s.history || []).length;
    sessionMeta.textContent = `${count} message${count === 1 ? '' : 's'}`;
  }

  function refreshSessionSelect() {
    if (!sessionSelect) return;
    sessionSelect.innerHTML = '';
    const ids = Object.keys(store.sessions).sort((a, b) =>
      (store.sessions[b].updated || 0) - (store.sessions[a].updated || 0)
    );
    ids.forEach(id => {
      const s = store.sessions[id];
      const count = (s.history || []).length;
      const opt = document.createElement('option');
      opt.value = id;
      opt.textContent = `${s.name || 'Untitled'}${count ? ` (${count})` : ''}`;
      if (id === store.activeId) opt.selected = true;
      sessionSelect.appendChild(opt);
    });
    updateSessionMeta();
  }

  // ─── Session ops ──────────────────────────────────────────────────────────
  function createSession(name) {
    const id = uid();
    const finalName = (name || '').trim() || `Session ${Object.keys(store.sessions).length + 1}`;
    store.sessions[id] = { id, name: finalName, created: Date.now(), updated: Date.now(), history: [] };
    store.activeId = id;
    injectedDocs = [];
    renderDocsBar();
    saveStore();
    refreshSessionSelect();
    renderHistory();
    addNotice(`New session “${finalName}” started. ⚡️`);
  }

  function switchSession(id) {
    if (!store.sessions[id] || id === store.activeId) return;
    store.activeId = id;
    injectedDocs = [];
    renderDocsBar();
    saveStore();
    refreshSessionSelect();
    renderHistory();
  }

  function renameActiveSession() {
    const s = activeSession();
    if (!s) return;
    const next = prompt('Rename session:', s.name);
    if (next === null) return;
    s.name = next.trim() || s.name;
    s.updated = Date.now();
    saveStore();
    refreshSessionSelect();
  }

  function deleteActiveSession() {
    const s = activeSession();
    if (!s) return;
    if (!confirm(`Delete session “${s.name}”?`)) return;
    delete store.sessions[s.id];
    const remaining = Object.keys(store.sessions);
    if (remaining.length === 0) {
      createSession('Session 1');
      return;
    }
    store.activeId = remaining[0];
    injectedDocs = [];
    renderDocsBar();
    saveStore();
    refreshSessionSelect();
    renderHistory();
  }

  // ─── Mercy Gate + Fast local response ─────────────────────────────────────
  function mercyGate(input) {
    const lower = (input || '').toLowerCase();
    if (/\b(kill|murder|harm|attack|weapon|bomb|exploit|hack into|steal|dox|swat|suicide|self[- ]?harm)\b/.test(lower)) {
      return {
        allowed: false,
        response: chatStr('chatReplyMercy')
      };
    }
    return { allowed: true };
  }

  function generateLocalResponse(userText) {
    const gate = mercyGate(userText);
    if (!gate.allowed) return gate.response;

    for (const entry of LOCAL_KNOWLEDGE) {
      if (entry.q.test(userText)) return chatStr(entry.k);
    }

    return chatStr('chatReplyFallback');
  }

  // ─── Local Backend ────────────────────────────────────────────────────────
  function renderLocalServerPresets() {
    if (localServerPresetsEl) {
      localServerPresetsEl.setAttribute('aria-label', chatLabel('chatPresetGroup', 'Local server presets'));
      var presets = localServerPresets();
      for (var i = 0; i < presets.length; i++) {
        var preset = presets[i];
        var btn = localServerPresetsEl.querySelector('[data-preset="' + preset.id + '"]');
        if (!btn) continue;
        btn.textContent = chatLabel(preset.labelKey, preset.label);
      }
    }
    if (localServerPresetNote) {
      localServerPresetNote.textContent = chatLabel('chatPresetNote', 'Pick a preset, then Connect. You can edit both fields.');
    }
  }

  function selectLocalServerPreset(presetId) {
    var filled = fillFromLocalServerPreset(presetId, {
      endpoint: backendEndpoint ? backendEndpoint.value : '',
      model: backendModel ? backendModel.value : '',
      connected: backendEnabled
    });
    if (!filled.applied) return;
    if (backendEndpoint) backendEndpoint.value = filled.endpoint;
    if (backendModel) backendModel.value = filled.model;
    if (!localServerPresetsEl) return;
    var buttons = localServerPresetsEl.querySelectorAll('[data-preset]');
    for (var i = 0; i < buttons.length; i++) {
      var on = buttons[i].getAttribute('data-preset') === presetId;
      buttons[i].setAttribute('aria-pressed', on ? 'true' : 'false');
      buttons[i].classList.toggle('local-preset-on', on);
    }
  }

  function setBackendUI(connected) {
    backendEnabled = connected;
    if (backendConnectBtn) backendConnectBtn.classList.toggle('hidden', connected);
    if (backendDisconnectBtn) backendDisconnectBtn.classList.toggle('hidden', !connected);
    if (backendStatus) {
      backendStatus.textContent = connected ? `Connected → ${backendConfig.model}` : 'Not connected';
      backendStatus.style.color = connected ? '#34d399' : '';
    }
    if (localBackendBtn) localBackendBtn.classList.toggle('backend-ready', connected);
    updatePathBadge();
    if (localLlmStatus) {
      localLlmStatus.textContent = connected
        ? `Local Server active (${backendConfig.model})`
        : (llmReady ? 'WebLLM active' : chatStr('chatStatusDefault'));
    }
  }

  async function connectBackend() {
    saveBackendConfig();
    const endpoint = backendConfig.endpoint.replace(/\/$/, '');
    if (!localServerEndpointAllowed(readNetMode(), endpoint)) {
      setBackendUI(false);
      if (backendStatus) {
        backendStatus.textContent = chatLabel('chatNetLoopbackOnly', 'Offline only allows a server on this machine (localhost, 127.0.0.1, or [::1]).');
      }
      addNotice(chatLabel('chatNetLoopbackOnly', 'Offline only allows a server on this machine (localhost, 127.0.0.1, or [::1]).'));
      return;
    }
    try {
      const res = await fetch(endpoint + '/models', { method: 'GET', signal: AbortSignal.timeout(4000) });
      if (!res.ok) throw new Error('Endpoint returned ' + res.status);
      setBackendUI(true);
      addNotice(`Local Server connected. ⚡️ Endpoint: ${endpoint}\nModel: ${backendConfig.model}\nStreaming enabled. TOLC 8 system prompt will be injected.`);
    } catch (err) {
      setBackendUI(false);
      addNotice(`Could not reach Local Server at ${endpoint}.\n\nMake sure Ollama (or LM Studio) is running and the endpoint + model name are correct.`);
    }
  }

  function disconnectBackend() {
    setBackendUI(false);
    addNotice('Local Server disconnected. Falling back to fast responder / WebLLM.');
  }

  /* chat-reply-budget-pure */
  // REPLY-BUDGET-1. max_tokens = clamp(ctx - ceil(promptChars/3) - 8*messageCount - 64, 256, ceiling).
  // Desktop ceiling is 2048. Phone WebLLM ceiling is 512. When contextTokens is unknown, max_tokens is that ceiling (Local Server uses 2048).
  // room below 256 does not send. Never invent a 4096 context.
  function replyCeilingForPath(phonePath) {
    return phonePath === true ? 512 : 2048;
  }
  function positiveContextTokens(value) {
    var n = value;
    if (n && typeof n === 'object') n = n.context_window_size;
    if (typeof n === 'number' && n > 0 && n !== Infinity) return n;
    return null;
  }

  // Source order for a loaded WebLLM 0.2.85 model:
  // 1. context_window_size on the chat config the engine stored at reload
  //    (mlc-chat-config.json, then the model record overrides, then ChatOptions).
  // 2. context_window_size set in ChatOptions at load, when that config is missing.
  // 3. Fallback: the prebuilt model record (top-level, else overrides.context_window_size).
  function contextTokensFromSources(usedConfig, chatOption, prebuiltRecord) {
    var used = positiveContextTokens(usedConfig);
    if (used) return used;
    var option = positiveContextTokens(chatOption);
    if (option) return option;
    if (prebuiltRecord && typeof prebuiltRecord === 'object') {
      var top = positiveContextTokens(prebuiltRecord.context_window_size);
      if (top) return top;
      var over = prebuiltRecord.overrides;
      if (over && typeof over === 'object') {
        var fromOver = positiveContextTokens(over.context_window_size);
        if (fromOver) return fromOver;
      }
    }
    return null;
  }

  function replyTokenBudget(input) {
    var promptChars = Number(input && input.promptChars) || 0;
    var messageCount = Number(input && input.messageCount) || 0;
    var ceiling = (input && typeof input.ceiling === 'number' && input.ceiling > 0) ? input.ceiling : 2048;
    var floor = 256;
    var estimate = Math.ceil(promptChars / 3) + (8 * messageCount) + 64;
    var known = input && typeof input.contextTokens === 'number' && input.contextTokens > 0;
    if (!known) {
      return { send: true, maxTokens: ceiling, contextTokens: null, estimate: estimate, room: null };
    }
    var room = input.contextTokens - estimate;
    if (room < floor) {
      return { send: false, maxTokens: 0, contextTokens: input.contextTokens, estimate: estimate, room: room };
    }
    var maxTokens = room > ceiling ? ceiling : room;
    return { send: true, maxTokens: maxTokens, contextTokens: input.contextTokens, estimate: estimate, room: room };
  }

  function promptCharsOfMessages(messages) {
    var n = 0;
    var list = messages || [];
    for (var i = 0; i < list.length; i++) {
      var item = list[i];
      if (!item) continue;
      var content = item.content != null ? item.content : item.text;
      n += String(content == null ? '' : content).length;
    }
    return n;
  }

  function modelMessagesFromHistory(systemContent, history, limit) {
    var messages = [{ role: 'system', content: String(systemContent == null ? '' : systemContent) }];
    var list = [];
    var src = history || [];
    for (var i = 0; i < src.length; i++) {
      var m = src[i];
      if (!m || m.notice) continue;
      var text = m.text != null ? m.text : (m.content != null ? m.content : '');
      if (!text) continue;
      list.push({ role: m.role === 'user' ? 'user' : 'assistant', content: String(text) });
    }
    if (typeof limit === 'number' && limit >= 0 && list.length > limit) {
      list = list.slice(list.length - limit);
    }
    for (var j = 0; j < list.length; j++) messages.push(list[j]);
    return messages;
  }

  function planReply(systemContent, history, limit, contextTokens, ceiling) {
    var messages = modelMessagesFromHistory(systemContent, history, limit);
    var promptChars = promptCharsOfMessages(messages);
    var budget = replyTokenBudget({
      contextTokens: contextTokens,
      promptChars: promptChars,
      messageCount: messages.length,
      ceiling: (typeof ceiling === 'number' && ceiling > 0) ? ceiling : 2048
    });
    return { messages: messages, promptChars: promptChars, messageCount: messages.length, budget: budget };
  }

  var CONTINUE_REPLY_LINE = 'Continue the previous reply from the last word. Do not restart.';

  function trailingCutOff(history) {
    var src = history || [];
    for (var i = src.length - 1; i >= 0; i--) {
      var m = src[i];
      if (!m || m.notice) continue;
      if ((m.role === 'rathor' || m.role === 'assistant') && m.cutOff) return m;
      return null;
    }
    return null;
  }

  function continueReplyMessages(systemContent, history, limit) {
    var planned = planReply(systemContent, history, limit, null);
    var messages = planned.messages.slice();
    var last = messages.length ? messages[messages.length - 1] : null;
    if (!(last && last.role === 'user' && last.content === CONTINUE_REPLY_LINE)) {
      messages.push({ role: 'user', content: CONTINUE_REPLY_LINE });
    }
    return messages;
  }

  function planContinue(systemContent, history, limit, contextTokens, ceiling) {
    var messages = continueReplyMessages(systemContent, history, limit);
    var promptChars = promptCharsOfMessages(messages);
    var budget = replyTokenBudget({
      contextTokens: contextTokens,
      promptChars: promptChars,
      messageCount: messages.length,
      ceiling: (typeof ceiling === 'number' && ceiling > 0) ? ceiling : 2048
    });
    return { messages: messages, promptChars: promptChars, messageCount: messages.length, budget: budget };
  }

  function choiceFinishReason(choice) {
    if (!choice || choice.finish_reason == null || choice.finish_reason === '') return null;
    return String(choice.finish_reason);
  }

  function turnWithFinish(text, finishReason) {
    var entry = { role: 'rathor', text: String(text == null ? '' : text) };
    if (finishReason === 'length') entry.cutOff = true;
    return entry;
  }
  /* chat-reply-budget-pure-end */

  function logReplyBudget(info) {
    try { console.info('[Ra-Thor reply-budget] ' + JSON.stringify(info)); } catch (e) {}
  }

  // WebLLM 0.2.85 stores the chat config it actually used on
  // engine.loadedModelIdToChatConfig (mlc-chat-config.json merged with the model
  // record overrides and any ChatOptions passed to reload). The running pipeline
  // copies that context_window_size onto contextWindowSize. Fall back to the
  // prebuilt model record. Do not assume 4096.
  function readLoadedContextTokens(engine, modelId) {
    var used = null;
    var fromOption = null;
    try {
      var cfgMap = engine && engine.loadedModelIdToChatConfig;
      var cfg = cfgMap && typeof cfgMap.get === 'function' ? cfgMap.get(modelId) : null;
      if (cfg && typeof cfg.context_window_size === 'number') used = cfg.context_window_size;
    } catch (e) {}
    try {
      var pipes = engine && engine.loadedModelIdToPipeline;
      var pipe = pipes && typeof pipes.get === 'function' ? pipes.get(modelId) : null;
      if (!(used > 0) && pipe && typeof pipe.contextWindowSize === 'number') used = pipe.contextWindowSize;
    } catch (e2) {}
    return contextTokensFromSources(used, fromOption, prebuiltRecordForModel(modelId));
  }

  function prebuiltRecordForModel(modelId) {
    for (var i = 0; i < webllmOptions.length; i++) {
      if (webllmOptions[i].id === modelId) return webllmOptions[i].rec || null;
    }
    var list = (webllmModule && webllmModule.prebuiltAppConfig && webllmModule.prebuiltAppConfig.model_list) || [];
    for (var j = 0; j < list.length; j++) {
      if (list[j] && list[j].model_id === modelId) return list[j];
    }
    return null;
  }

  function completionTokensOf(engine, modelId, usage) {
    if (usage && typeof usage.completion_tokens === 'number') return usage.completion_tokens;
    try {
      var pipes = engine && engine.loadedModelIdToPipeline;
      var pipe = pipes && typeof pipes.get === 'function' ? pipes.get(modelId) : null;
      if (pipe && typeof pipe.getCurRoundDecodingTotalTokens === 'function') {
        return pipe.getCurRoundDecodingTotalTokens();
      }
    } catch (e) {}
    return null;
  }

  function applyChoicePayload(parsed, state) {
    var choice = parsed && parsed.choices && parsed.choices[0];
    var reason = choiceFinishReason(choice);
    if (reason) state.finishReason = reason;
    if (parsed && parsed.usage && typeof parsed.usage.completion_tokens === 'number') {
      state.completionTokens = parsed.usage.completion_tokens;
    }
    if (choice || (parsed && parsed.usage)) state.parsed = true;
    var delta = choice && choice.delta && choice.delta.content;
    var message = choice && choice.message && choice.message.content;
    if (delta) state.full += delta;
    else if (message && !state.sawDelta) state.full += message;
    if (delta) state.sawDelta = true;
    return state;
  }

  async function generateWithBackend(userText, mode) {
    if (!backendEnabled) return null;
    if (typeof userText !== 'string') return null;

    const hist = getHistory();
    const plan = mode === 'continue'
      ? planContinue(systemPreamble() + getDocumentContext(), hist, 14, null)
      : planReply(systemPreamble() + getDocumentContext(), hist, 14, null);
    const messages = plan.messages;
    const budget = plan.budget;
    logReplyBudget({
      path: 'local-server',
      contextTokens: null,
      max_tokens: budget.maxTokens,
      promptChars: plan.promptChars,
      messageCount: plan.messageCount,
      send: budget.send,
      ceiling: 2048
    });
    if (!budget.send) {
      addNotice(chatLabel('chatContextFull', 'Context is full. Start a new chat or remove documents to continue.'));
      return '';
    }

    const endpoint = backendConfig.endpoint.replace(/\/$/, '') + '/chat/completions';

    try {
      const res = await fetch(endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: backendConfig.model,
          messages,
          temperature: 0.7,
          max_tokens: budget.maxTokens,
          stream: true
        })
      });
      if (!res.ok) throw new Error('Backend HTTP ' + res.status);

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      var state = { full: '', finishReason: null, completionTokens: null, sawDelta: false, parsed: false };
      let buffer = '';
      var raw = '';
      const { msgDiv, textDiv } = addMessage('', 'rathor', false, null, true);

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        var piece = decoder.decode(value, { stream: true });
        raw += piece;
        buffer += piece;
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed) continue;
          var data = trimmed;
          if (trimmed.startsWith('data:')) data = trimmed.slice(5).trim();
          if (!data || data === '[DONE]') continue;
          if (data.charAt(0) !== '{') continue;
          try {
            applyChoicePayload(JSON.parse(data), state);
            if (state.full && msgDiv && textDiv) {
              msgDiv.rawText = state.full;
              textDiv.innerHTML = renderText(state.full);
              chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'auto' });
            }
          } catch (e) {}
        }
      }
      var leftover = buffer.trim();
      if (leftover) {
        var tail = leftover.indexOf('data:') === 0 ? leftover.slice(5).trim() : leftover;
        if (tail && tail !== '[DONE]' && tail.charAt(0) === '{') {
          try { applyChoicePayload(JSON.parse(tail), state); } catch (e2) {}
        }
      }
      if (!state.parsed && raw.trim().charAt(0) === '{') {
        try { applyChoicePayload(JSON.parse(raw), state); } catch (e3) {}
      }
      var full = state.full;
      finalizeStreamingMessage(msgDiv, textDiv, full.trim() || '(empty response)', state.finishReason);
      logReplyBudget({
        path: 'local-server',
        finish_reason: state.finishReason,
        completion_tokens: state.completionTokens,
        chars: full.length,
        cutOff: state.finishReason === 'length'
      });
      return full.trim();
    } catch (err) {
      console.error('[Ra-Thor Backend]', err);
      return null;
    }
  }

  // ─── WebLLM ───────────────────────────────────────────────────────────────
  function updateLlmUI(state, extra = '') {
    if (!localLlmBtn || !localLlmStatus) return;
    llmUiState = state || 'idle';
    if (state === 'unsupported') {
      localLlmBtn.disabled = true;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> ' + chatStr('chatNotAvailable');
      localLlmBtn.classList.remove('llm-ready');
      if (!backendEnabled) localLlmStatus.textContent = extra || 'Not supported on this device';
      if (localLlmProgress) localLlmProgress.style.width = '0%';
    } else if (state === 'loading') {
      localLlmBtn.disabled = true;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Loading…';
      localLlmStatus.textContent = extra || 'Downloading model…';
      if (localLlmProgress) localLlmProgress.style.width = '5%';
    } else if (state === 'ready') {
      localLlmBtn.disabled = false;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> WebLLM Ready';
      localLlmBtn.classList.add('llm-ready');
      if (!backendEnabled) localLlmStatus.textContent = 'On-device model active';
      if (localLlmProgress) localLlmProgress.style.width = '100%';
    } else if (state === 'error') {
      localLlmBtn.disabled = false;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> Try again';
      localLlmBtn.classList.remove('llm-ready');
      localLlmStatus.textContent = extra || 'Load failed';
      if (localLlmProgress) localLlmProgress.style.width = '0%';
    } else {
      localLlmBtn.disabled = false;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> WebLLM';
      localLlmBtn.classList.remove('llm-ready');
      if (!backendEnabled) localLlmStatus.textContent = chatStr('chatStatusDefault');
      if (localLlmProgress) localLlmProgress.style.width = '0%';
    }
    var pickerHidden = !webllmPicker || webllmPicker.classList.contains('hidden');
    var header = headerLlmButtonState({
      pickerPresent: !!webllmPicker,
      pickerHidden: pickerHidden,
      uiState: llmUiState
    });
    if (header.action === 'none') {
      localLlmBtn.disabled = true;
      if (pickerHidden && state !== 'unsupported' && state !== 'loading') {
        localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> ' + header.label;
      }
    }
    if (header.action === 'retry') {
      localLlmBtn.disabled = false;
      localLlmBtn.innerHTML = '<i class="fa-solid fa-microchip"></i> ' + header.label;
      localLlmBtn.classList.remove('llm-ready');
    }
    localLlmBtn.setAttribute('data-llm-action', header.action);
    localLlmBtn.setAttribute('aria-disabled', localLlmBtn.disabled ? 'true' : 'false');
    localLlmBtn.title = header.title;
    updatePathBadge();
  }

  function applyWebllmStaticCopy() {
    if (webllmThirdParty) {
      webllmThirdParty.textContent = chatLabel('chatWebllmThirdParty', 'Third-party models under their own licenses. Not made by Rathor.ai. Not reviewed or endorsed by their authors.');
    }
    if (webllmDownloadNote) {
      webllmDownloadNote.textContent = chatLabel('chatWebllmFirstDownload', "The first download of each model comes from Hugging Face and GitHub (raw.githubusercontent.com, which serves the model's code file) and needs the network. After that it runs in this browser.");
    }
    if (webllmSizeFetchNote) {
      webllmSizeFetchNote.textContent = chatLabel('chatWebllmSizeFetch', 'A small size file is fetched to show the download size.');
    }
    if (webllmOtherNote) {
      webllmOtherNote.textContent = chatLabel('chatWebllmOtherModel', 'Any other model: Local Server (Ollama).');
    }
    var phoneUa = typeof navigator !== 'undefined' && navigator.userAgent ? navigator.userAgent : '';
    var phoneTouchPoints = typeof navigator !== 'undefined' && typeof navigator.maxTouchPoints === 'number' ? navigator.maxTouchPoints : 0;
    var phoneLines = phoneCapNotes(webllmPhonePath, phoneUa, phoneTouchPoints);
    if (webllmPhoneMayNotRun) {
      webllmPhoneMayNotRun.textContent = phoneLines[0] ? chatLabel('chatPhoneMayNotRun', phoneLines[0]) : '';
      webllmPhoneMayNotRun.classList.toggle('hidden', !phoneLines[0]);
    }
    if (webllmPhoneStorage) {
      webllmPhoneStorage.textContent = phoneLines[1] ? chatLabel('chatPhoneStorageEvict', phoneLines[1]) : '';
      webllmPhoneStorage.classList.toggle('hidden', !phoneLines[1]);
    }
  }

  /* chat-models-1-pure */
  function isLoopbackChatEndpoint(endpoint) {
    try {
      var url = new URL(endpoint);
      var host = String(url.hostname || '').replace(/^\[|\]$/g, '').toLowerCase();
      return host === 'localhost' || host === '127.0.0.1' || host === '::1';
    } catch (e) {
      return false;
    }
  }

  function localServerEndpointAllowed(mode, endpoint) {
    if (mode !== 'offline-only') return true;
    return isLoopbackChatEndpoint(endpoint);
  }

  function webllmDownloadAllowed(mode, onLine) {
    if (mode === 'offline-only') return false;
    if (onLine === false) return false;
    return true;
  }

  function readNetMode() {
    try {
      if (localStorage.getItem('rathor-net-mode-v1') === 'offline-only') return 'offline-only';
    } catch (e) {}
    return 'network-on';
  }

  function writeNetMode(mode) {
    var next = mode === 'offline-only' ? 'offline-only' : 'network-on';
    try { localStorage.setItem('rathor-net-mode-v1', next); } catch (e) {}
    return next;
  }

  function webllmBadgeLabel(phase, pct) {
    if (phase === 'downloading') return 'Downloading ' + (typeof pct === 'number' ? pct : 0) + '%';
    if (phase === 'partial') return 'Partly downloaded';
    if (phase === 'ready') return 'On this device · works offline';
    return 'Not on this device';
  }

  function webllmActionLabel(phase) {
    if (phase === 'downloading') return 'Stop';
    if (phase === 'partial' || phase === 'ready') return 'Delete';
    return 'Download';
  }

  function webllmRowTransition(row, action, ctx) {
    var phase = row && row.phase ? row.phase : 'absent';
    var consent = row && row.consent ? row.consent : null;
    var offlineOnly = !!(ctx && ctx.offlineOnly);
    var onLine = !ctx || ctx.onLine !== false;
    var next = { phase: phase, consent: consent };
    if (action === 'cancel') {
      next.consent = null;
      return { row: next, effect: null };
    }
    if (action === 'tap-download') {
      if (phase !== 'absent') return { row: next, effect: null };
      if (offlineOnly || !onLine) return { row: next, effect: null };
      next.consent = 'download';
      return { row: next, effect: null };
    }
    if (action === 'confirm-download') {
      if (consent !== 'download') return { row: next, effect: null };
      if (offlineOnly || !onLine) {
        next.consent = null;
        return { row: next, effect: null };
      }
      if (ctx && ctx.heavyBlocked) return { row: next, effect: null };
      next.consent = null;
      next.phase = 'downloading';
      return { row: next, effect: 'download' };
    }
    if (action === 'stop') {
      if (phase !== 'downloading') return { row: next, effect: null };
      next.phase = 'partial';
      next.consent = null;
      return { row: next, effect: 'stop' };
    }
    if (action === 'tap-delete') {
      if (phase !== 'partial' && phase !== 'ready') return { row: next, effect: null };
      next.consent = 'delete';
      return { row: next, effect: null };
    }
    if (action === 'confirm-delete') {
      if (consent !== 'delete') return { row: next, effect: null };
      next.consent = null;
      next.phase = 'absent';
      return { row: next, effect: 'delete' };
    }
    if (action === 'use') {
      if (phase !== 'ready') return { row: next, effect: null };
      if (ctx && ctx.heavy) {
        next.consent = 'heavy-use';
        return { row: next, effect: null };
      }
      return { row: next, effect: 'use' };
    }
    if (action === 'confirm-heavy-use') {
      if (consent !== 'heavy-use') return { row: next, effect: null };
      if (ctx && ctx.heavyBlocked) return { row: next, effect: null };
      next.consent = null;
      return { row: next, effect: 'use' };
    }
    return { row: next, effect: null };
  }

  function absoluteScriptUrl(scriptSrc, relativePath) {
    var abs = new URL(relativePath, scriptSrc).href;
    return abs.split('#')[0].split('?')[0];
  }

  function modelCacheUrlPrefix(modelUrl) {
    var url = String(modelUrl || '');
    if (!url) return '';
    if (url.charAt(url.length - 1) !== '/') url += '/';
    try { return new URL(url).href; } catch (e) { return url; }
  }

  function isWebllmOwnedCache(name) {
    if (String(name).indexOf('webllm') === -1) return false;
    return name === 'webllm/model' || name === 'webllm/wasm' || name === 'webllm/config';
  }

  // Pinned record only. A download stored under the previous revision must not
  // count as cached for the pinned model. Delete uses requestMatchesPurge.
  function requestMatchesModel(requestUrl, modelUrl, modelLib) {
    var url = String(requestUrl || '');
    if (!url) return false;
    var prefix = modelCacheUrlPrefix(modelUrl);
    if (prefix && url.indexOf(prefix) !== -1) return true;
    if (modelLib && url === String(modelLib)) return true;
    return false;
  }

  function legacyResolveMainPrefix(modelUrl) {
    var prefix = modelCacheUrlPrefix(modelUrl);
    if (!prefix) return '';
    var origin = 'https://huggingface.co/mlc-ai/';
    if (prefix.indexOf(origin) !== 0) return '';
    var tail = prefix.slice(origin.length);
    var slash = tail.indexOf('/');
    if (slash < 1) return '';
    return origin + tail.slice(0, slash) + '/resolve/' + 'main' + '/';
  }

  function legacyWasmLibUrl(modelLib) {
    var url = String(modelLib || '');
    var marker = '/binary-mlc-llm-libs/';
    var at = url.indexOf(marker);
    if (at === -1) return '';
    var rest = url.slice(at + marker.length);
    var slash = rest.indexOf('/');
    if (slash < 1) return '';
    var floating = 'main';
    if (rest.slice(0, slash) === floating) return url;
    return url.slice(0, at + marker.length) + floating + rest.slice(slash);
  }

  function requestMatchesPurge(requestUrl, modelUrl, modelLib) {
    if (requestMatchesModel(requestUrl, modelUrl, modelLib)) return true;
    var url = String(requestUrl || '');
    if (!url) return false;
    var legacyPrefix = legacyResolveMainPrefix(modelUrl);
    if (legacyPrefix && legacyPrefix !== modelCacheUrlPrefix(modelUrl) && url.indexOf(legacyPrefix) !== -1) return true;
    var legacyLib = legacyWasmLibUrl(modelLib);
    if (legacyLib && legacyLib !== String(modelLib || '') && url === legacyLib) return true;
    return false;
  }

  function purgeOwnedModelEntries(stores, modelUrl, modelLib) {
    var next = {};
    Object.keys(stores || {}).forEach(function (name) {
      var urls = (stores[name] || []).slice();
      if (isWebllmOwnedCache(name)) {
        urls = urls.filter(function (url) { return !requestMatchesPurge(url, modelUrl, modelLib); });
      }
      next[name] = urls;
    });
    return next;
  }

  function modelFilesRemain(stores, modelUrl, modelLib) {
    var names = Object.keys(stores || {});
    for (var i = 0; i < names.length; i++) {
      if (!isWebllmOwnedCache(names[i])) continue;
      var urls = stores[names[i]] || [];
      for (var r = 0; r < urls.length; r++) {
        if (requestMatchesModel(urls[r], modelUrl, modelLib)) return true;
      }
    }
    return false;
  }

  function phaseAfterLocalDelete(stores, modelUrl, modelLib) {
    var next = purgeOwnedModelEntries(stores, modelUrl, modelLib);
    return modelFilesRemain(next, modelUrl, modelLib) ? 'partial' : 'absent';
  }

  function tensorManifestDownloadBytes(manifest) {
    var records = manifest && manifest.records;
    if (!records || !records.length) return null;
    var sum = 0;
    for (var i = 0; i < records.length; i++) {
      var n = records[i] && records[i].nbytes;
      if (typeof n !== 'number' || n !== Math.floor(n) || n < 0) return null;
      sum += n;
    }
    return sum > 0 ? sum : null;
  }

  function formatByteMegabytes(bytes) {
    if (typeof bytes !== 'number' || bytes <= 0) return '';
    var mb = Math.round((bytes / 1000000) * 10) / 10;
    var text = mb === Math.round(mb) ? String(Math.round(mb)) : mb.toFixed(1);
    return text + ' MB';
  }

  function downloadConsentText(base, bytes) {
    var text = 'Download ' + base + ' from Hugging Face and GitHub to this device?';
    var size = formatByteMegabytes(bytes);
    if (size) text += ' Download size: ' + size + '.';
    text += ' A small size file is fetched to show the download size.';
    return text;
  }

  // Tiers follow the selected record's pinned vram_required_MB.
  // Light is below 1200 MB. Heavy starts at 3000 MB. Mid is the span between.
  function webllmTierFromVram(vramMb) {
    if (typeof vramMb !== 'number' || !(vramMb > 0)) return '';
    if (vramMb < 1200) return 'Light';
    if (vramMb < 3000) return 'Mid';
    return 'Heavy';
  }

  function heavyGateRequired(tier) {
    return tier === 'Heavy';
  }

  function formatStorageQuota(bytes) {
    if (typeof bytes !== 'number' || !(bytes > 0)) return '';
    if (bytes >= 1000000000) {
      var gb = Math.round((bytes / 1000000000) * 10) / 10;
      var text = gb === Math.round(gb) ? String(Math.round(gb)) : gb.toFixed(1);
      return text + ' GB';
    }
    return formatByteMegabytes(bytes);
  }

  function adapterLimitsLabel(limits) {
    if (!limits || typeof limits.maxBufferSize !== 'number' || !(limits.maxBufferSize > 0)) return '';
    var text = 'GPU buffer limit: ' + formatByteMegabytes(limits.maxBufferSize);
    if (typeof limits.maxStorageBufferBindingSize === 'number' && limits.maxStorageBufferBindingSize > 0) {
      text += '. GPU storage buffer limit: ' + formatByteMegabytes(limits.maxStorageBufferBindingSize);
    }
    return text;
  }

  function storageTotalLabel(estimate) {
    if (!estimate || typeof estimate.quota !== 'number' || !(estimate.quota > 0)) return '';
    var shown = formatStorageQuota(estimate.quota);
    return shown ? ('Storage total: ' + shown) : '';
  }

  function heavyGateDecision(input) {
    var tier = input && input.tier;
    if (!heavyGateRequired(tier)) return { required: false, allow: true, note: '' };
    var limitsLabel = adapterLimitsLabel(input && input.limits);
    var totalLabel = storageTotalLabel(input && input.estimate);
    var parts = [];
    parts.push(limitsLabel || 'GPU adapter limits are unavailable.');
    parts.push(totalLabel || 'Storage total is unavailable.');
    var allow = !!limitsLabel;
    var need = input && input.needBytes;
    var estimate = input && input.estimate;
    if (allow && input && input.purpose === 'download' && typeof need === 'number' && need > 0 && estimate && typeof estimate.quota === 'number') {
      var usage = typeof estimate.usage === 'number' && estimate.usage > 0 ? estimate.usage : 0;
      if (estimate.quota - usage < need) {
        allow = false;
        parts.push('Not enough storage for this download.');
      }
    }
    return { required: true, allow: allow, note: parts.join(' ') };
  }

  function storedModelAfterDelete(stored, deletedBase) {
    if (stored && stored === deletedBase) return '';
    return stored || '';
  }

  function headerLlmButtonState(input) {
    var ui = input && input.uiState ? input.uiState : 'idle';
    var present = !!(input && input.pickerPresent);
    var hidden = !present || !!(input && input.pickerHidden);
    if (ui === 'loading') {
      return { disabled: true, label: 'Loading…', action: 'none', title: 'The model list is loading.' };
    }
    if (ui === 'unsupported') {
      return { disabled: true, label: 'Not available', action: 'none', title: 'The model list is not available on this device.' };
    }
    if (ui === 'error') {
      return { disabled: false, label: 'Try again', action: 'retry', title: 'Try loading the model list again.' };
    }
    if (hidden) {
      return { disabled: true, label: 'Models list unavailable', action: 'none', title: 'The model list is not on this page.' };
    }
    if (ui === 'ready') {
      return { disabled: false, label: 'WebLLM Ready', action: 'focus', title: 'Show the model list.' };
    }
    return { disabled: false, label: 'WebLLM', action: 'focus', title: 'Show the model list.' };
  }

  function deleteConsentText(base, bytes) {
    var text = 'Delete ' + base + ' from this device?';
    var size = formatByteMegabytes(bytes);
    if (size) text += ' This frees about ' + size + '.';
    return text;
  }

  function keepCuratedRowOnPhone(phonePath, vramMb, maxVramMb, phoneRow) {
    if (!phonePath) return true;
    if (phoneRow !== true) return false;
    return typeof vramMb === 'number' && vramMb <= maxVramMb;
  }

  function listedModelBase(stored, listedBases, defaultBase) {
    if (!stored) return '';
    if (listedBases.indexOf(stored) !== -1) return stored;
    return defaultBase;
  }

  function rememberedModelPlan(stored, listedBases, defaultBase) {
    return {
      active: listedModelBase(stored, listedBases, defaultBase),
      stored: stored || '',
      // An empty key highlights no row. A stored base above the phone cap highlights
      // the listed default and keeps the stored value, so init does not rewrite the key.
      writeDefault: false
    };
  }

  function canonicalStoredBase(stored, defaultBase) {
    if (stored === 'gemma-2-2b-it') return defaultBase || '';
    return stored || '';
  }

  function retiredPickerFallback(plan, stored, defaultBase) {
    if (stored !== 'gemma-2-2b-it') return plan;
    var next = defaultBase || '';
    return { active: next, stored: next, writeDefault: true };
  }

  // Both Gemma weights used these vendored wasm file names. The 1k ids share the same repos.
  function retiredGemmaTargets() {
    var ids = ['gemma-2-2b-it-q4f16_1-MLC', 'gemma-2-2b-it-q4f32_1-MLC'];
    var files = [
      'gemma-2-2b-it-q4f16_1_cs1k-webgpu.wasm',
      'gemma-2-2b-it-q4f32_1_cs1k-webgpu.wasm'
    ];
    var targets = [];
    for (var i = 0; i < ids.length; i++) {
      targets.push({
        model: 'https://huggingface.co/mlc-ai/' + ids[i] + '/resolve/' + 'main' + '/',
        model_lib: 'https://raw.githubusercontent.com/mlc-ai/binary-mlc-llm-libs/' + 'main' + '/web-llm-models/v0_2_84/base/' + files[i]
      });
    }
    return targets;
  }

  function purgeTargetEntries(stores, targets) {
    var next = stores;
    for (var i = 0; i < (targets || []).length; i++) {
      next = purgeOwnedModelEntries(next, targets[i].model, targets[i].model_lib);
    }
    return next;
  }

  function storesAfterGemmaFallback(cacheStores, idbStores, stored) {
    if (stored !== 'gemma-2-2b-it') return { caches: cacheStores, indexedDB: idbStores };
    var targets = retiredGemmaTargets();
    return {
      caches: purgeTargetEntries(cacheStores, targets),
      indexedDB: purgeTargetEntries(idbStores, targets)
    };
  }

  function phoneHighlightPlan(phonePath, stored, listedBases, ready, desktopActive) {
    var qwen = 'Qwen2.5-0.5B-Instruct';
    var kept = stored || '';
    var listed = listedBases || [];
    if (phonePath !== true || listed.indexOf(qwen) === -1) {
      return { active: desktopActive || '', stored: kept, writeDefault: false };
    }
    // A stored key that is not listed on the phone highlights Qwen. The key itself is kept.
    if (!kept || listed.indexOf(kept) === -1 || ready !== true) {
      return { active: qwen, stored: kept, writeDefault: false };
    }
    return { active: desktopActive || '', stored: kept, writeDefault: false };
  }

  function phoneWeakLightNote(phonePath, base) {
    if (phonePath !== true) return '';
    if (base === 'SmolLM2-360M-Instruct' || base === 'Llama-3.2-1B-Instruct') {
      return 'Often fails to run on phones. Qwen 0.5B is the supported Light row.';
    }
    return '';
  }

  function appleStorageEvictUa(ua, touchPoints) {
    var text = String(ua || '');
    if (/iPhone|iPad/i.test(text)) return true;
    return /Macintosh/i.test(text) && Number(touchPoints) > 0;
  }

  function phoneCapNotes(phonePath, ua, touchPoints) {
    if (!phonePath) return [];
    var lines = ['This model may not run on this device. Copy Context works everywhere.'];
    if (appleStorageEvictUa(ua, touchPoints)) {
      lines.push('Safari may evict downloaded models when storage is low.');
    }
    return lines;
  }

  /* connect-local-presets */
  function localServerPresets() {
    return [
      { id: 'ollama', labelKey: 'chatPresetOllama', label: 'Ollama', endpoint: 'http://localhost:11434/v1', model: 'llama3.2' },
      { id: 'lmstudio', labelKey: 'chatPresetLmStudio', label: 'LM Studio', endpoint: 'http://localhost:1234/v1', model: 'local-model' },
      { id: 'llamacpp', labelKey: 'chatPresetLlamaCpp', label: 'llama.cpp', endpoint: 'http://localhost:8080/v1', model: 'llama' },
      { id: 'vllm', labelKey: 'chatPresetVllm', label: 'vLLM', endpoint: 'http://localhost:8000/v1', model: 'default' }
    ];
  }

  function fillFromLocalServerPreset(presetId, fields) {
    var list = localServerPresets();
    var found = null;
    for (var i = 0; i < list.length; i++) {
      if (list[i].id === presetId) found = list[i];
    }
    var endpoint = fields && fields.endpoint != null ? fields.endpoint : '';
    var model = fields && fields.model != null ? fields.model : '';
    var connected = !!(fields && fields.connected);
    if (!found) {
      return { endpoint: endpoint, model: model, connected: connected, applied: false, effect: null };
    }
    return {
      endpoint: found.endpoint,
      model: found.model,
      connected: connected,
      applied: true,
      effect: null
    };
  }

  function webllmRowUseLabel(ready, loadedId, rowId, storedBase, rowBase) {
    if (ready === true && loadedId && rowId && loadedId === rowId) return 'In use';
    if (storedBase && rowBase && storedBase === rowBase) return 'Selected';
    return '';
  }

  function localSendRoute(ready, engineOn, storedBase, listedBases) {
    if (ready === true && engineOn === true) return 'generate';
    var listed = listedBases || [];
    if (storedBase && listed.indexOf(storedBase) !== -1) return 'not-loaded';
    return 'fallback';
  }

  function httpStatusOf(err) {
    if (!err) return 0;
    if (typeof err.status === 'number') return err.status;
    if (typeof err.statusCode === 'number') return err.statusCode;
    var msg = String(err.message || err);
    var matched = msg.match(/\b(401|403)\b/);
    return matched ? Number(matched[1]) : 0;
  }

  function rowLoadErrorText(err) {
    var status = httpStatusOf(err);
    if (status === 401 || status === 403) return 'Accept the license on the model page.';
    var msg = String((err && err.message) || err || '').replace(/\s+/g, ' ').trim();
    if (!msg) msg = 'Load failed';
    if (msg.length > 140) msg = msg.slice(0, 137) + '...';
    return msg;
  }

  function phoneLightLogFields(phone, shaderF16, modelId, ready, errorText) {
    return {
      phone: phone === true,
      'shader-f16': shaderF16 === true,
      model_id: modelId || '',
      llmReady: ready === true,
      error: errorText || ''
    };
  }
  /* chat-models-1-pure-end */

  function readStoredModelBase() {
    var stored = '';
    try { stored = localStorage.getItem(WEBLLM_MODEL_KEY) || ''; } catch (e) { return ''; }
    return canonicalStoredBase(stored, WEBLLM_DEFAULT_BASE);
  }

  function rowErrorLabel(text) {
    if (text === 'Accept the license on the model page.') return chatLabel('chatModelLicense', text);
    return text || '';
  }

  function listedModelBases() {
    var listed = [];
    for (var i = 0; i < webllmOptions.length; i++) listed.push(webllmOptions[i].entry.base);
    return listed;
  }

  function phoneLightModelId() {
    if (llmReady && llmEngine) return llmModelId || '';
    var stored = readStoredModelBase();
    if (!stored || listedModelBases().indexOf(stored) === -1) return '';
    var opt = optionByBase(stored);
    return opt ? opt.id : '';
  }

  function logPhoneLight(errorText) {
    var fields = phoneLightLogFields(
      webllmPhonePath === true,
      webllmShaderF16 === true,
      phoneLightModelId(),
      llmReady === true && !!llmEngine,
      errorText || ''
    );
    console.info('[Ra-Thor phone-light] ' + JSON.stringify(fields));
  }

  function quantIdFor(entry) {
    return webllmShaderF16 ? entry.q4f16 : entry.q4f32;
  }

  function optionByBase(base) {
    for (var i = 0; i < webllmOptions.length; i++) {
      if (webllmOptions[i].entry.base === base) return webllmOptions[i];
    }
    return null;
  }

  function ensureRowRuntime(base) {
    if (!webllmRowRuntime[base]) {
      webllmRowRuntime[base] = { phase: 'absent', consent: null, progress: 0, downloading: false, downloadBytes: null, heavyNote: '', heavyAllow: true, loadError: '' };
    }
    return webllmRowRuntime[base];
  }

  function modelGpuMemoryLabel(rec) {
    var mb = rec && rec.vram_required_MB;
    return (typeof mb === 'number') ? ('GPU memory needed: about ' + mb + ' MB') : '';
  }

  function renderNetMode() {
    var mode = readNetMode();
    var online = typeof navigator === 'undefined' || navigator.onLine !== false;
    if (netModeOfflineBtn) netModeOfflineBtn.setAttribute('aria-pressed', mode === 'offline-only' ? 'true' : 'false');
    if (netModeNetworkBtn) netModeNetworkBtn.setAttribute('aria-pressed', mode === 'network-on' ? 'true' : 'false');
    if (netConnection) {
      netConnection.textContent = online
        ? chatLabel('chatNetConnected', 'Connected')
        : chatLabel('chatNetNone', 'No connection');
    }
    if (netModeNote) {
      netModeNote.textContent = mode === 'offline-only'
        ? chatLabel('chatNetOfflineLine', "Offline only: Lattice Chat won't download models or contact any server except your own machine.")
        : chatLabel('chatNetOnLine', 'Network on. A download starts only after you confirm it.');
    }
    if (netModeOfflineNote) {
      netModeOfflineNote.classList.toggle('hidden', mode !== 'offline-only');
      netModeOfflineNote.textContent = (mode === 'offline-only' && webllmDownloadCancelled)
        ? 'Offline only is on. Download cancelled. Models already on this device still work.'
        : 'Offline only is on. Models already on this device still work.';
    }
  }

  async function modelFilesCached(rec) {
    if (!rec || typeof caches === 'undefined' || !caches.keys) return false;
    var names;
    try { names = await caches.keys(); } catch (e) { return false; }
    for (var i = 0; i < names.length; i++) {
      if (!isWebllmOwnedCache(names[i])) continue;
      var cache;
      try { cache = await caches.open(names[i]); } catch (e) { continue; }
      var reqs = [];
      try { reqs = await cache.keys(); } catch (e) { reqs = []; }
      for (var r = 0; r < reqs.length; r++) {
        var url = reqs[r] && reqs[r].url ? reqs[r].url : '';
        if (requestMatchesModel(url, rec.model, rec.model_lib)) return true;
      }
    }
    return false;
  }

  async function purgeCacheApiModel(modelUrl, modelLib) {
    if (typeof caches === 'undefined' || !caches.keys) return;
    var names;
    try { names = await caches.keys(); } catch (e) { return; }
    for (var i = 0; i < names.length; i++) {
      if (!isWebllmOwnedCache(names[i])) continue;
      var cache;
      try { cache = await caches.open(names[i]); } catch (e) { continue; }
      var reqs = [];
      try { reqs = await cache.keys(); } catch (e) { reqs = []; }
      for (var r = 0; r < reqs.length; r++) {
        var url = reqs[r] && reqs[r].url ? reqs[r].url : '';
        if (!requestMatchesPurge(url, modelUrl, modelLib)) continue;
        try { await cache.delete(reqs[r]); } catch (e2) {}
      }
    }
  }

  // WebLLM 0.2.85 prebuiltAppConfig.cacheBackend is "cache" (Cache API).
  // ArtifactIndexedDBCache is the other backend: database name is the scope
  // (webllm/model, webllm/wasm, webllm/config) and the object store is "urls".
  function openListedWebllmDb(name) {
    return new Promise(function (resolve, reject) {
      var req = indexedDB.open(name);
      var created = false;
      req.onupgradeneeded = function () {
        created = true;
        try { req.transaction.abort(); } catch (e) {}
      };
      req.onsuccess = function () {
        if (created) {
          try { req.result.close(); } catch (e2) {}
          reject(new Error('refused to create ' + name));
          return;
        }
        resolve(req.result);
      };
      req.onerror = function () { reject(req.error); };
    });
  }

  async function purgeIndexedDbModel(modelUrl, modelLib) {
    if (typeof indexedDB === 'undefined' || typeof indexedDB.databases !== 'function') return;
    var listed;
    try { listed = await indexedDB.databases(); } catch (e) { return; }
    for (var i = 0; i < listed.length; i++) {
      var name = listed[i] && listed[i].name;
      if (!isWebllmOwnedCache(name)) continue;
      var db;
      try { db = await openListedWebllmDb(name); } catch (eOpen) { continue; }
      try {
        if (!db.objectStoreNames.contains('urls')) continue;
        await new Promise(function (resolve, reject) {
          var tx = db.transaction(['urls'], 'readwrite');
          var store = tx.objectStore('urls');
          var cursorReq = store.openCursor();
          cursorReq.onerror = function () { reject(cursorReq.error); };
          cursorReq.onsuccess = function () {
            var cursor = cursorReq.result;
            if (!cursor) return;
            var key = cursor.key == null ? '' : String(cursor.key);
            if (requestMatchesPurge(key, modelUrl, modelLib)) cursor.delete();
            cursor.continue();
          };
          tx.oncomplete = function () { resolve(); };
          tx.onerror = function () { reject(tx.error); };
          tx.onabort = function () { reject(tx.error || new Error('indexedDB abort')); };
        });
      } catch (eTx) {
      } finally {
        try { db.close(); } catch (eClose) {}
      }
    }
  }

  async function purgeModelLeftovers(rec) {
    if (!rec) return;
    await purgeCacheApiModel(rec.model, rec.model_lib);
    await purgeIndexedDbModel(rec.model, rec.model_lib);
  }

  async function purgeRetiredGemmaCaches() {
    var targets = retiredGemmaTargets();
    for (var i = 0; i < targets.length; i++) {
      await purgeCacheApiModel(targets[i].model, targets[i].model_lib);
      await purgeIndexedDbModel(targets[i].model, targets[i].model_lib);
    }
  }

  async function refreshRowPhase(opt) {
    var rt = ensureRowRuntime(opt.entry.base);
    if (rt.downloading) return;
    var full = false;
    try {
      full = !!(webllmModule && webllmAppConfig && await webllmModule.hasModelInCache(opt.id, webllmAppConfig));
    } catch (e) {
      full = false;
    }
    if (full) {
      rt.phase = 'ready';
      return;
    }
    var files = false;
    try { files = await modelFilesCached(opt.rec); } catch (e) { files = false; }
    rt.phase = files ? 'partial' : 'absent';
  }

  function renderWebllmRows() {
    if (!webllmRows) return;
    var listedBases = [];
    for (var i = 0; i < webllmOptions.length; i++) listedBases.push(webllmOptions[i].entry.base);
    var storedNow = readStoredModelBase();
    var desktopPlan = rememberedModelPlan(storedNow, listedBases, WEBLLM_DEFAULT_BASE);
    var active = phoneHighlightPlan(webllmPhonePath, storedNow, listedBases, !!(llmReady && llmEngine), desktopPlan.active).active;
    var downloadBlocked = !webllmDownloadAllowed(readNetMode(), typeof navigator === 'undefined' || navigator.onLine !== false);
    var online = typeof navigator === 'undefined' || navigator.onLine !== false;
    webllmRows.replaceChildren();
    var lastTier = '';
    webllmOptions.forEach(function (opt) {
      var base = opt.entry.base;
      var rt = ensureRowRuntime(base);
      var phase = rt.downloading ? 'downloading' : rt.phase;
      var gpu = modelGpuMemoryLabel(opt.rec);
      var tier = webllmTierFromVram(opt.rec && opt.rec.vram_required_MB);
      if (tier && tier !== lastTier) {
        var heading = document.createElement('p');
        heading.className = 'webllm-tier';
        heading.textContent = tier;
        webllmRows.appendChild(heading);
        lastTier = tier;
      }
      var row = document.createElement('div');
      row.className = 'webllm-row' + (active === base ? ' webllm-row-active' : '');
      row.setAttribute('data-base', base);
      if (tier) row.setAttribute('data-tier', tier);

      var top = document.createElement('div');
      top.className = 'webllm-row-top';
      var copy = document.createElement('div');
      copy.className = 'webllm-row-copy';
      var name = document.createElement('p');
      name.className = 'webllm-row-name';
      name.textContent = base;
      var meta = document.createElement('p');
      meta.className = 'webllm-row-meta';
      if (gpu) meta.appendChild(document.createTextNode(gpu));
      if (tier) meta.appendChild(document.createTextNode((gpu ? ' · ' : '') + tier));
      var links = opt.entry.links || [];
      if (links.length) {
        meta.appendChild(document.createTextNode((gpu || tier) ? ' · License: ' : 'License: '));
        links.forEach(function (link, i) {
          if (i) meta.appendChild(document.createTextNode(' · '));
          var a = document.createElement('a');
          a.href = link.href;
          a.target = '_blank';
          a.rel = 'noopener';
          a.textContent = link.text;
          meta.appendChild(a);
        });
      }
      if (opt.entry.builtWithLlama) meta.appendChild(document.createTextNode(' · Built with Llama'));
      copy.appendChild(name);
      if (opt.entry.desktopLabel) {
        var desk = document.createElement('p');
        desk.className = 'webllm-row-meta webllm-row-desktop';
        desk.textContent = opt.entry.desktopLabel;
        copy.appendChild(desk);
      }
      copy.appendChild(meta);
      top.appendChild(copy);

      var badge = document.createElement('span');
      badge.className = 'webllm-badge';
      badge.textContent = webllmBadgeLabel(phase, rt.progress);
      top.appendChild(badge);

      if (!rt.consent) {
        var action = document.createElement('button');
        action.type = 'button';
        action.className = 'ctrl-btn text-xs px-2';
        action.textContent = webllmActionLabel(phase);
        if (phase === 'downloading') action.setAttribute('data-act', 'stop');
        else if (phase === 'partial' || phase === 'ready') action.setAttribute('data-act', 'tap-delete');
        else action.setAttribute('data-act', 'tap-download');
        if (action.textContent === 'Download' && downloadBlocked) action.disabled = true;
        top.appendChild(action);
        var useLabel = webllmRowUseLabel(!!(llmReady && llmEngine), llmModelId, opt.id, readStoredModelBase(), base);
        if (useLabel === 'In use') {
          var used = document.createElement('span');
          used.className = 'webllm-badge';
          used.textContent = useLabel;
          top.appendChild(used);
        } else {
          if (useLabel === 'Selected') {
            var selected = document.createElement('span');
            selected.className = 'webllm-badge';
            selected.textContent = useLabel;
            top.appendChild(selected);
          }
          if (phase === 'ready') {
            var useBtn = document.createElement('button');
            useBtn.type = 'button';
            useBtn.className = 'ctrl-btn text-xs px-2';
            useBtn.textContent = 'Use';
            useBtn.setAttribute('data-act', 'use');
            top.appendChild(useBtn);
          }
        }
      }
      row.appendChild(top);

      if (opt.entry.smallReplyNote) {
        var small = document.createElement('p');
        small.className = 'webllm-row-note';
        small.textContent = 'Small models can give wrong or inappropriate replies.';
        row.appendChild(small);
      }

      var weakLight = phoneWeakLightNote(webllmPhonePath, base);
      if (weakLight) {
        var weak = document.createElement('p');
        weak.className = 'webllm-row-note';
        weak.setAttribute('data-phone-weak-light', '1');
        weak.textContent = chatLabel('chatPhoneWeakLight', weakLight);
        row.appendChild(weak);
      }

      if (rt.loadError) {
        var errNote = document.createElement('p');
        errNote.className = 'webllm-row-note';
        errNote.setAttribute('data-load-error', '1');
        errNote.textContent = rowErrorLabel(rt.loadError);
        row.appendChild(errNote);
      }

      if (!online && phase !== 'ready') {
        var need = document.createElement('p');
        need.className = 'webllm-row-note';
        need.textContent = chatLabel('chatNetNeedsConnection', 'Download needs a connection.');
        row.appendChild(need);
      }

      if (rt.consent === 'download' || rt.consent === 'delete' || rt.consent === 'heavy-use') {
        var consent = document.createElement('div');
        consent.className = 'webllm-consent';
        var ask = document.createElement('p');
        if (rt.consent === 'download') ask.textContent = downloadConsentText(base, rt.downloadBytes);
        else if (rt.consent === 'heavy-use') ask.textContent = 'Use ' + base + ' on this device?';
        else ask.textContent = deleteConsentText(base, rt.downloadBytes);
        consent.appendChild(ask);
        if ((rt.consent === 'download' || rt.consent === 'heavy-use') && tier === 'Heavy' && rt.heavyNote) {
          var gateNote = document.createElement('p');
          gateNote.className = 'webllm-row-note';
          gateNote.textContent = rt.heavyNote;
          consent.appendChild(gateNote);
        }
        if (rt.consent === 'download' || rt.consent === 'heavy-use') {
          var termsNote = document.createElement('p');
          termsNote.className = 'webllm-row-note';
          termsNote.appendChild(document.createTextNode('By confirming, you agree to this model\u2019s licence and use policy and to the '));
          var termsLink = document.createElement('a');
          termsLink.href = '/third-party-models.html#model-terms';
          termsLink.target = '_blank';
          termsLink.rel = 'noopener';
          termsLink.textContent = 'model terms';
          termsNote.appendChild(termsLink);
          termsNote.appendChild(document.createTextNode('.'));
          consent.appendChild(termsNote);
        }
        var yes = document.createElement('button');
        yes.type = 'button';
        yes.className = 'ctrl-btn text-xs px-2';
        if (rt.consent === 'download') {
          yes.textContent = 'Confirm download';
          yes.setAttribute('data-act', 'confirm-download');
        } else if (rt.consent === 'heavy-use') {
          yes.textContent = 'Confirm use';
          yes.setAttribute('data-act', 'confirm-heavy-use');
        } else {
          yes.textContent = 'Confirm delete';
          yes.setAttribute('data-act', 'confirm-delete');
        }
        if ((rt.consent === 'download' || rt.consent === 'heavy-use') && tier === 'Heavy' && rt.heavyAllow === false) {
          yes.disabled = true;
        }
        var no = document.createElement('button');
        no.type = 'button';
        no.className = 'ctrl-btn text-xs px-2';
        no.textContent = 'Cancel';
        no.setAttribute('data-act', 'cancel');
        consent.appendChild(yes);
        consent.appendChild(no);
        row.appendChild(consent);
      }
      webllmRows.appendChild(row);
    });
  }

  async function unloadWebllmEngine() {
    llmLoadToken += 1;
    var engine = llmEngine;
    llmEngine = null;
    llmReady = false;
    llmLoading = false;
    if (engine && typeof engine.unload === 'function') {
      try { await engine.unload(); } catch (err) {
        console.error('[Ra-Thor WebLLM] unload', err);
      }
    }
    Object.keys(webllmRowRuntime).forEach(function (base) {
      var rowState = webllmRowRuntime[base];
      if (!rowState.downloading) return;
      rowState.downloading = false;
      if (rowState.phase === 'downloading') rowState.phase = 'partial';
    });
  }

  async function waitForServiceWorkerReady() {
    if (typeof navigator === 'undefined' || !navigator.serviceWorker || !navigator.serviceWorker.ready) return;
    try {
      var reg = navigator.serviceWorker.getRegistration ? await navigator.serviceWorker.getRegistration() : null;
      if (!reg && !navigator.serviceWorker.controller) return;
      await navigator.serviceWorker.ready;
    } catch (e) {}
  }

  async function cacheVendoredWebllmScript() {
    if (typeof caches === 'undefined' || !caches.open || !WEBLLM_SCRIPT_URL) return;
    await waitForServiceWorkerReady();
    try {
      var cache = await caches.open(WEBLLM_SCRIPT_CACHE);
      await cache.add(WEBLLM_SCRIPT_URL);
    } catch (err) {
      console.error('[Ra-Thor WebLLM] script cache', err);
    }
  }

  async function fetchTensorDownloadBytes(rec) {
    if (!webllmDownloadAllowed(readNetMode(), typeof navigator === 'undefined' || navigator.onLine !== false)) return null;
    var prefix = modelCacheUrlPrefix(rec && rec.model);
    if (!prefix || typeof fetch !== 'function') return null;
    var res = await fetch(new URL('tensor-cache.json', prefix).href);
    if (!res || !res.ok) {
      var failed = new Error('Model file fetch failed' + (res && res.status ? ' (' + res.status + ')' : ''));
      if (res && typeof res.status === 'number') failed.status = res.status;
      throw failed;
    }
    return tensorManifestDownloadBytes(await res.json());
  }

  async function cachedTensorDownloadBytes(rec) {
    if (typeof caches === 'undefined' || !caches.keys || !caches.open) return null;
    var prefix = modelCacheUrlPrefix(rec && rec.model);
    if (!prefix) return null;
    var names;
    try { names = await caches.keys(); } catch (e) { return null; }
    if (names.indexOf('webllm/model') === -1) return null;
    try {
      var cache = await caches.open('webllm/model');
      var hit = await cache.match(new URL('tensor-cache.json', prefix).href);
      if (!hit) return null;
      return tensorManifestDownloadBytes(await hit.json());
    } catch (e2) {
      return null;
    }
  }

  async function startWebllmDownload(base) {
    if (!webllmDownloadAllowed(readNetMode(), navigator.onLine !== false)) return;
    await cacheVendoredWebllmScript();
    await loadWebllmModel(base, true);
  }

  async function loadWebllmModel(base, fromDownload) {
    var opt = optionByBase(base);
    if (!opt) return;
    if (!webllmModule) {
      try { webllmModule = await import(WEBLLM_VENDOR); } catch (err) {
        console.error('[Ra-Thor WebLLM]', err);
        return;
      }
    }
    if (llmEngine || llmLoading) await unloadWebllmEngine();
    var token = llmLoadToken;
    var rt = ensureRowRuntime(base);
    rt.loadError = '';
    llmModelId = opt.id;
    if (fromDownload) {
      rt.downloading = true;
      rt.consent = null;
      rt.phase = 'downloading';
      rt.progress = 0;
      llmLoading = true;
      updateLlmUI('loading', webllmBadgeLabel('downloading', 0));
      renderWebllmRows();
    }
    var engine = null;
    try {
      ensureWebllmAppConfig(webllmModule);
      engine = new webllmModule.MLCEngine({
        appConfig: webllmAppConfig,
        initProgressCallback: function (report) {
          if (token !== llmLoadToken || !fromDownload) return;
          var pct = Math.round((report.progress || 0) * 100);
          rt.progress = pct;
          var node = webllmRows && webllmRows.querySelector('.webllm-row[data-base="' + base + '"] .webllm-badge');
          if (node) node.textContent = webllmBadgeLabel('downloading', pct);
          if (localLlmProgress) localLlmProgress.style.width = Math.max(5, pct) + '%';
          if (localLlmStatus) localLlmStatus.textContent = webllmBadgeLabel('downloading', pct);
        }
      });
      llmEngine = engine;
      await engine.reload(opt.id);
      if (token !== llmLoadToken) return;
      var full = false;
      try { full = await webllmModule.hasModelInCache(opt.id, webllmAppConfig); } catch (e) { full = false; }
      rt.downloading = false;
      llmLoading = false;
      if (full) {
        llmReady = true;
        rt.phase = 'ready';
        rt.loadError = '';
        try { localStorage.setItem(WEBLLM_MODEL_KEY, base); } catch (e) {}
        updateLlmUI('ready');
        addNotice('WebLLM loaded (' + opt.id + '). ⚡️ Generation now runs entirely in the browser.');
      } else {
        llmReady = false;
        llmEngine = null;
        try { await engine.unload(); } catch (e) {}
        rt.phase = (await modelFilesCached(opt.rec)) ? 'partial' : 'absent';
        updateLlmUI('idle');
      }
      logPhoneLight('');
    } catch (err) {
      if (token !== llmLoadToken) return;
      console.error('[Ra-Thor WebLLM]', err);
      rt.downloading = false;
      llmLoading = false;
      llmReady = false;
      var failedEngine = llmEngine || engine;
      llmEngine = null;
      if (failedEngine && typeof failedEngine.unload === 'function') {
        try { await failedEngine.unload(); } catch (e2) {}
      }
      rt.phase = (await modelFilesCached(opt.rec)) ? 'partial' : 'absent';
      rt.loadError = rowLoadErrorText(err);
      updateLlmUI('error', 'Load failed');
      var rowNote = rowErrorLabel(rt.loadError);
      logPhoneLight(rowNote);
      if (rt.loadError === 'Accept the license on the model page.') addNotice(rowNote);
      else addNotice('WebLLM failed to load. Use Local Server or **Copy Context**.');
    }
    renderWebllmRows();
  }

  async function stopWebllmDownload(base) {
    await unloadWebllmEngine();
    var rt = ensureRowRuntime(base);
    rt.downloading = false;
    rt.consent = null;
    rt.progress = 0;
    rt.phase = 'partial';
    updateLlmUI('idle');
    renderWebllmRows();
  }

  async function deleteWebllmModel(base) {
    var opt = optionByBase(base);
    if (!opt) return;
    if ((llmEngine || llmReady || llmLoading) && llmModelId === opt.id) await unloadWebllmEngine();
    if (readNetMode() !== 'offline-only' && webllmModule && webllmModule.deleteModelAllInfoInCache) {
      try {
        ensureWebllmAppConfig(webllmModule);
        await webllmModule.deleteModelAllInfoInCache(opt.id, webllmAppConfig);
      } catch (err) {
        console.error('[Ra-Thor WebLLM] delete', err);
      }
    }
    try { await purgeModelLeftovers(opt.rec); } catch (err2) {
      console.error('[Ra-Thor WebLLM] delete leftovers', err2);
    }
    try {
      if (storedModelAfterDelete(localStorage.getItem(WEBLLM_MODEL_KEY), base) === '') {
        localStorage.removeItem(WEBLLM_MODEL_KEY);
      }
    } catch (e3) {}
    var rt = ensureRowRuntime(base);
    rt.downloading = false;
    rt.consent = null;
    rt.progress = 0;
    rt.downloadBytes = null;
    await refreshRowPhase(opt);
    renderWebllmRows();
  }

  async function useWebllmModel(base) {
    var opt = optionByBase(base);
    var rt = ensureRowRuntime(base);
    if (!opt || rt.phase !== 'ready') return;
    try { localStorage.setItem(WEBLLM_MODEL_KEY, base); } catch (e) {}
    if (llmReady && llmEngine && llmModelId === opt.id) {
      renderWebllmRows();
      return;
    }
    if (llmEngine || llmLoading) await unloadWebllmEngine();
    await loadWebllmModel(base, false);
  }

  async function readHeavyGate(tier, purpose, needBytes) {
    var limits = null;
    var estimate = null;
    try {
      if (navigator.gpu && navigator.gpu.requestAdapter) {
        var adapter = await navigator.gpu.requestAdapter();
        limits = adapter && adapter.limits ? adapter.limits : null;
      }
    } catch (e) { limits = null; }
    try {
      if (navigator.storage && typeof navigator.storage.estimate === 'function') {
        estimate = await navigator.storage.estimate();
      }
    } catch (e2) { estimate = null; }
    return heavyGateDecision({
      tier: tier,
      limits: limits,
      estimate: estimate,
      needBytes: needBytes,
      purpose: purpose
    });
  }

  async function persistOriginStorage() {
    try {
      if (navigator.storage && typeof navigator.storage.persist === 'function') {
        await navigator.storage.persist();
      }
    } catch (e) {}
  }

  async function onWebllmRowAction(base, action) {
    var opt = optionByBase(base);
    var tier = webllmTierFromVram(opt && opt.rec ? opt.rec.vram_required_MB : null);
    var rt = ensureRowRuntime(base);
    var heavy = heavyGateRequired(tier);
    var heavyBlocked = false;
    if (heavy && (action === 'confirm-download' || action === 'confirm-heavy-use')) {
      var gateNow = await readHeavyGate(tier, action === 'confirm-download' ? 'download' : 'use', rt.downloadBytes);
      rt.heavyNote = gateNow.note;
      rt.heavyAllow = gateNow.allow;
      heavyBlocked = !gateNow.allow;
    }
    var ctx = {
      offlineOnly: readNetMode() === 'offline-only',
      onLine: navigator.onLine !== false,
      heavy: heavy,
      heavyBlocked: heavyBlocked
    };
    var result = webllmRowTransition(
      { phase: rt.downloading ? 'downloading' : rt.phase, consent: rt.consent },
      action,
      ctx
    );
    rt.consent = result.row.consent;
    if (action === 'tap-download' && result.row.consent === 'download') {
      // tensor-cache.json stays before Confirm so the consent line can show the summed size.
      // The picker states that this small size file is fetched.
      try {
        rt.downloadBytes = opt ? await fetchTensorDownloadBytes(opt.rec) : null;
      } catch (err) {
        rt.downloadBytes = null;
        rt.loadError = rowLoadErrorText(err);
        logPhoneLight(rowErrorLabel(rt.loadError));
      }
      if (heavy) {
        var dlGate = await readHeavyGate(tier, 'download', rt.downloadBytes);
        rt.heavyNote = dlGate.note;
        rt.heavyAllow = dlGate.allow;
      } else {
        rt.heavyNote = '';
        rt.heavyAllow = true;
      }
      renderWebllmRows();
      return;
    }
    if (action === 'use' && result.row.consent === 'heavy-use') {
      var useGate = await readHeavyGate(tier, 'use', null);
      rt.heavyNote = useGate.note;
      rt.heavyAllow = useGate.allow;
      rt.consent = 'heavy-use';
      renderWebllmRows();
      return;
    }
    if (action === 'tap-delete' && result.row.consent === 'delete') {
      var delOpt = optionByBase(base);
      if (rt.downloadBytes == null && delOpt) rt.downloadBytes = await cachedTensorDownloadBytes(delOpt.rec);
      renderWebllmRows();
      return;
    }
    if (result.effect === 'download') {
      if (heavy) {
        if (heavyBlocked) {
          rt.consent = 'download';
          renderWebllmRows();
          return;
        }
        await persistOriginStorage();
      }
      await startWebllmDownload(base);
      return;
    }
    if (result.effect === 'stop') {
      await stopWebllmDownload(base);
      return;
    }
    if (result.effect === 'delete') {
      await deleteWebllmModel(base);
      return;
    }
    if (result.effect === 'use') {
      if (heavy) {
        if (heavyBlocked) {
          rt.consent = 'heavy-use';
          renderWebllmRows();
          return;
        }
        await persistOriginStorage();
      }
      await useWebllmModel(base);
      return;
    }
    if (!rt.downloading) rt.phase = result.row.phase;
    renderWebllmRows();
  }

  async function initWebllmPicker() {
    renderNetMode();
    if (!webllmPicker) {
      webllmPickerReady = true;
      return false;
    }
    webllmPicker.classList.remove('hidden');
    applyWebllmStaticCopy();
    webllmShaderF16 = false;
    try {
      var adapter = await navigator.gpu.requestAdapter();
      webllmShaderF16 = !!(adapter && adapter.features && adapter.features.has('shader-f16'));
    } catch (e) {
      webllmShaderF16 = false;
    }
    try {
      webllmModule = webllmModule || await import(WEBLLM_VENDOR);
    } catch (err) {
      console.error('[Ra-Thor WebLLM]', err);
      webllmPicker.classList.add('hidden');
      webllmPickerReady = true;
      updateLlmUI('error', 'Load failed');
      logPhoneLight(rowLoadErrorText(err));
      return false;
    }
    webllmAppConfig = curatedWebllmAppConfig(webllmModule);
    var byId = new Map();
    (webllmAppConfig.model_list || []).forEach(function (rec) {
      if (rec && rec.model_id) byId.set(rec.model_id, rec);
    });
    webllmOptions = [];
    WEBLLM_CURATED.forEach(function (entry) {
      var id = quantIdFor(entry);
      var rec = byId.get(id);
      if (!rec) return;
      if (!keepCuratedRowOnPhone(webllmPhonePath, rec.vram_required_MB, PHONE_MAX_VRAM_MB, entry.phoneRow === true)) return;
      webllmOptions.push({ entry: entry, id: id, rec: rec });
    });
    var listedBases = [];
    for (var b = 0; b < webllmOptions.length; b++) listedBases.push(webllmOptions[b].entry.base);
    var rawStored = '';
    try { rawStored = localStorage.getItem(WEBLLM_MODEL_KEY) || ''; } catch (e) {}
    var storedBase = canonicalStoredBase(rawStored, WEBLLM_DEFAULT_BASE);
    var plan = rememberedModelPlan(storedBase, listedBases, WEBLLM_DEFAULT_BASE);
    plan = retiredPickerFallback(plan, rawStored, WEBLLM_DEFAULT_BASE);
    if (rawStored === 'gemma-2-2b-it') {
      try { await purgeRetiredGemmaCaches(); } catch (eGemma) {
        console.error('[Ra-Thor WebLLM] gemma cache', eGemma);
      }
    }
    if (plan.writeDefault) {
      try { localStorage.setItem(WEBLLM_MODEL_KEY, WEBLLM_DEFAULT_BASE); } catch (e2) {}
    }
    if (!webllmOptions.length) {
      webllmPicker.classList.add('hidden');
      webllmPickerReady = true;
      updateLlmUI('error', 'Load failed');
      logPhoneLight('Load failed');
      return false;
    }
    for (var i = 0; i < webllmOptions.length; i++) {
      await refreshRowPhase(webllmOptions[i]);
    }
    webllmPickerReady = true;
    renderWebllmRows();
    logPhoneLight('');
    return true;
  }


  async function generateWithLocalLLM(userText, mode) {
    if (!llmEngine || !llmReady) return null;
    if (typeof userText !== 'string') return null;
    const hist = getHistory();
    const contextTokens = readLoadedContextTokens(llmEngine, llmModelId);
    const tokenCeiling = replyCeilingForPath(webllmPhonePath);
    const plan = mode === 'continue'
      ? planContinue(systemPreamble() + getDocumentContext(), hist, 10, contextTokens, tokenCeiling)
      : planReply(systemPreamble() + getDocumentContext(), hist, 10, contextTokens, tokenCeiling);
    const messages = plan.messages;
    const budget = plan.budget;
    logReplyBudget({
      path: 'webllm',
      modelId: llmModelId,
      contextTokens: contextTokens,
      max_tokens: budget.maxTokens,
      promptChars: plan.promptChars,
      messageCount: plan.messageCount,
      send: budget.send,
      ceiling: tokenCeiling
    });
    if (!budget.send) {
      addNotice(chatLabel('chatContextFull', 'Context is full. Start a new chat or remove documents to continue.'));
      return '';
    }

    var msgDiv = null;
    var textDiv = null;
    try {
      const stream = await llmEngine.chat.completions.create({
        messages, temperature: 0.7, max_tokens: budget.maxTokens, stream: true
      });
      let full = '';
      var finishReason = null;
      var usage = null;
      const opened = addMessage('', 'rathor', false, null, true);
      msgDiv = opened && opened.msgDiv;
      textDiv = opened && opened.textDiv;
      for await (const chunk of stream) {
        const choice = chunk && chunk.choices && chunk.choices[0];
        var reason = choiceFinishReason(choice);
        if (reason) finishReason = reason;
        if (chunk && chunk.usage) usage = chunk.usage;
        const delta = (choice && choice.delta && choice.delta.content) || '';
        if (delta) {
          full += delta;
          if (msgDiv && textDiv) {
            msgDiv.rawText = full;
            textDiv.innerHTML = renderText(full);
            chatMessages.scrollTo({ top: chatMessages.scrollHeight, behavior: 'auto' });
          }
        }
      }
      var completionTokens = completionTokensOf(llmEngine, llmModelId, usage);
      finalizeStreamingMessage(msgDiv, textDiv, full.trim() || '(empty)', finishReason);
      logReplyBudget({
        path: 'webllm',
        modelId: llmModelId,
        finish_reason: finishReason,
        completion_tokens: completionTokens,
        chars: full.length,
        cutOff: finishReason === 'length',
        max_tokens: budget.maxTokens,
        contextTokens: contextTokens
      });
      return full.trim();
    } catch (err) {
      try {
        const reply = await llmEngine.chat.completions.create({ messages, temperature: 0.7, max_tokens: budget.maxTokens });
        const choice = reply && reply.choices && reply.choices[0];
        var nonStreamReason = choiceFinishReason(choice);
        const text = ((choice && choice.message && choice.message.content) || '').trim();
        var tokens = completionTokensOf(llmEngine, llmModelId, reply && reply.usage);
        logReplyBudget({
          path: 'webllm-nonstream',
          modelId: llmModelId,
          finish_reason: nonStreamReason,
          completion_tokens: tokens,
          chars: text.length,
          cutOff: nonStreamReason === 'length',
          max_tokens: budget.maxTokens,
          contextTokens: contextTokens
        });
        if (!text) return null;
        if (msgDiv && textDiv) {
          finalizeStreamingMessage(msgDiv, textDiv, text, nonStreamReason);
        } else {
          addMessage(text, 'rathor', true, null, false, { finishReason: nonStreamReason });
        }
        return text;
      } catch (e2) {
        return null;
      }
    }
  }

  // ─── STT ──────────────────────────────────────────────────────────────────
  function initSpeechRecognition() {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      if (micBtn) { micBtn.disabled = true; micBtn.title = 'Speech recognition not supported'; }
      return;
    }
    recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = 'en-US';
    recognition.onstart = () => { isListening = true; if (micBtn) micBtn.classList.add('listening'); };
    recognition.onresult = (event) => {
      let interim = '', final = '';
      for (let i = event.resultIndex; i < event.results.length; i++) {
        const t = event.results[i][0].transcript;
        if (event.results[i].isFinal) final += t; else interim += t;
      }
      if (chatInput) chatInput.value = final || interim;
    };
    recognition.onend = () => {
      isListening = false;
      if (micBtn) micBtn.classList.remove('listening');
      // Voice input only types into the message box; the visitor presses Send (matches the button tip).
    };
    recognition.onerror = () => { isListening = false; if (micBtn) micBtn.classList.remove('listening'); };
  }

  function toggleMic() {
    if (!recognition) { addNotice('Speech recognition is not available in this browser.'); return; }
    if (isListening) recognition.stop();
    else { try { recognition.start(); } catch (e) {} }
  }

  // ─── Core send ────────────────────────────────────────────────────────────
  async function continueCutOffReply() {
    if (continueSending) return;
    if (!trailingCutOff(getHistory())) return;
    continueSending = true;
    removeContinueControls();
    try {
      var reply = null;
      if (backendEnabled) await generateWithBackend(CONTINUE_REPLY_LINE, 'continue');
      else if (llmReady && llmEngine) await generateWithLocalLLM(CONTINUE_REPLY_LINE, 'continue');
    } finally {
      continueSending = false;
      if (trailingCutOff(getHistory())) {
        var lines = chatMessages ? chatMessages.querySelectorAll('.reply-cut-off') : [];
        var line = lines.length ? lines[lines.length - 1] : null;
        var row = line && line.closest ? line.closest('.message') : null;
        if (row) attachContinueButton(row);
      }
    }
  }

  async function sendMessage() {
    if (!chatInput) return;
    const text = chatInput.value.trim();
    if (!text) return;
    addMessage(text, 'user');
    chatInput.value = '';

    if (backendEnabled) {
      const reply = await generateWithBackend(text);
      if (reply === null) addMessage(generateLocalResponse(text) + '\n\n(Local Server request failed)', 'rathor');
      return;
    }
    if (localSendRoute(llmReady === true, !!llmEngine, readStoredModelBase(), listedModelBases()) === 'not-loaded') {
      var notLoaded = chatLabel('chatModelNotLoaded', 'This model is not loaded. Tap Use.');
      addNotice(notLoaded);
      logPhoneLight(notLoaded);
      return;
    }
    if (llmReady && llmEngine) {
      const reply = await generateWithLocalLLM(text);
      if (reply === null) addMessage(generateLocalResponse(text), 'rathor');
      return;
    }
    setTimeout(() => addMessage(generateLocalResponse(text), 'rathor'), 180 + Math.random() * 220);
  }

  // ─── Export / Import / Copy ───────────────────────────────────────────────
  function exportSession() {
    const s = activeSession();
    if (!s) return;
    downloadJSON({
      version: '14.18.0',
      exported: new Date().toISOString(),
      sessionName: s.name,
      stewardship: 'Sherif (AlphaProMega) Botros — Sole Steward',
      history: s.history
    }, `rathor-${(s.name || 'session').replace(/[^a-z0-9]/gi, '-').toLowerCase()}-${Date.now()}.json`);
  }

  function exportAllSessions() {
    downloadJSON({
      version: '14.18.0',
      exported: new Date().toISOString(),
      stewardship: 'Sherif (AlphaProMega) Botros — Sole Steward',
      activeId: store.activeId,
      sessions: store.sessions
    }, `rathor-all-sessions-backup-${Date.now()}.json`);
  }

  function downloadJSON(obj, filename) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url; a.download = filename; a.click();
    URL.revokeObjectURL(url);
  }

  function importSession(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
      try {
        const data = JSON.parse(e.target.result);
        if (data.sessions && typeof data.sessions === 'object') {
          if (!confirm('Restore full multi-session backup? Current sessions will be replaced.')) return;
          store.sessions = data.sessions;
          store.activeId = data.activeId && data.sessions[data.activeId] ? data.activeId : Object.keys(data.sessions)[0];
          saveStore();
          refreshSessionSelect();
          renderHistory();
          addNotice('Full session backup restored.');
          return;
        }
        if (Array.isArray(data.history)) {
          const name = data.sessionName || 'Imported Session';
          const id = uid();
          store.sessions[id] = { id, name, created: Date.now(), updated: Date.now(), history: data.history };
          store.activeId = id;
          saveStore();
          refreshSessionSelect();
          renderHistory();
          addNotice(`Session “${name}” imported.`);
        } else {
          addNotice('Import failed — unrecognised format.');
        }
      } catch (err) {
        addNotice('Import failed — could not parse JSON.');
      }
    };
    reader.readAsText(file);
  }

  function buildContextPrompt() {
    const s = activeSession();
    const hist = s ? s.history : [];
    const lines = [
      SYSTEM_PROMPT.trim(),
    ];
    var reply = replyInClause();
    if (reply) lines.push('', reply);
    lines.push(
      '',
      'You are continuing a conversation that began on the Rathor.ai offline Lattice Chat (rathor.ai/chat.html).',
      '',
      'Conversation history (generated on-device):'
    );
    hist.forEach(m => {
      if (!m || m.notice) return;
      lines.push(`${m.role === 'user' ? 'Human' : 'Rathor.ai'}: ${m.text}`);
    });
    if (injectedDocs.length > 0) {
      lines.push('', '--- Injected Documents ---');
      injectedDocs.forEach(d => { lines.push(`### ${d.name}`); lines.push(d.content); lines.push(''); });
      lines.push('--- End Documents ---');
    }
    lines.push('', 'Continue naturally. Outputs remain drafts.');
    return lines.join('\n');
  }

  function copyContext() {
    copyText(buildContextPrompt()).then(() => {
      addNotice('Context copied. ⚡️ Paste it into any public LLM to continue with full generative power.');
    });
  }

  // ─── Voice settings ───────────────────────────────────────────────────────
  function applyVoiceSettingsFromUI() {
    const pitchEl = document.getElementById('voice-pitch');
    const rateEl = document.getElementById('voice-rate');
    const volumeEl = document.getElementById('voice-volume');
    const enabledEl = document.getElementById('tts-enabled');
    if (pitchEl) voiceSettings.pitch = parseFloat(pitchEl.value);
    if (rateEl) voiceSettings.rate = parseFloat(rateEl.value);
    if (volumeEl) voiceSettings.volume = parseFloat(volumeEl.value);
    if (enabledEl) {
      voiceSettings.enabled = enabledEl.checked;
      voiceSettings.readAloudChoice = enabledEl.checked ? 'on' : 'off';
    }
    const presetEl = document.getElementById('voice-preset');
    const nameEl = document.getElementById('voice-name');
    if (presetEl) {
      const previous = voiceSettings.voicePreset;
      voiceSettings.voicePreset = presetEl.value;
      if (VOICE_PRESETS.indexOf(voiceSettings.voicePreset) !== -1 && voiceSettings.voicePreset !== previous) retuneForPreset(previous, voiceSettings.voicePreset);
    }
    if (nameEl) voiceSettings.voiceName = nameEl.value;
    normalizeVoiceSettings();
    saveSettings();
  }

  function syncUIFromSettings() {
    const pitchEl = document.getElementById('voice-pitch');
    const rateEl = document.getElementById('voice-rate');
    const volumeEl = document.getElementById('voice-volume');
    const enabledEl = document.getElementById('tts-enabled');
    if (pitchEl) { pitchEl.value = voiceSettings.pitch; document.getElementById('pitch-value').textContent = voiceSettings.pitch; }
    if (rateEl) { rateEl.value = voiceSettings.rate; document.getElementById('rate-value').textContent = voiceSettings.rate; }
    if (volumeEl) { volumeEl.value = voiceSettings.volume; document.getElementById('voice-volume-value').textContent = voiceSettings.volume; }
    if (enabledEl) enabledEl.checked = voiceSettings.enabled;
    const presetEl = document.getElementById('voice-preset');
    const nameEl = document.getElementById('voice-name');
    if (presetEl) { presetEl.value = voiceSettings.voicePreset || 'auto'; panelPreset = presetEl.value; }
    populateVoiceList();
    if (nameEl) nameEl.value = voiceSettings.voiceName || '';
  }

  // ─── Wire UI ──────────────────────────────────────────────────────────────
  if (sendBtn) sendBtn.addEventListener('click', sendMessage);
  if (chatMessages) {
    chatMessages.addEventListener('click', function (ev) {
      var btn = ev.target && ev.target.closest ? ev.target.closest('.reply-continue') : null;
      if (!btn || btn.disabled) return;
      if (btn.getAttribute('data-armed') !== '1') {
        var row = btn.closest('.message');
        if (row && !row.querySelector('.reply-continue-consent')) {
          var consent = document.createElement('p');
          consent.className = 'reply-continue-consent';
          consent.textContent = chatLabel('chatReplyContinueLine', CONTINUE_REPLY_LINE);
          btn.parentNode.insertBefore(consent, btn);
        }
        btn.setAttribute('data-armed', '1');
        return;
      }
      continueCutOffReply();
    });
  }
  if (micBtn) micBtn.addEventListener('click', toggleMic);
  if (chatInput) {
    chatInput.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
    });
  }
  if (docBtn && docFileInput) {
    docBtn.addEventListener('click', () => docFileInput.click());
    docFileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) handleDocumentUpload(e.target.files[0]);
      e.target.value = '';
    });
  }
  if (searchInput) {
    let searchTimer = null;
    searchInput.addEventListener('input', () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => renderHistory(searchInput.value), 180);
    });
  }
  if (newBtn) newBtn.addEventListener('click', () => {
    const name = prompt('Name for the new session (optional):');
    if (name === null) return;
    createSession(name);
  });
  if (sessionSelect) sessionSelect.addEventListener('change', (e) => switchSession(e.target.value));
  if (renameBtn) renameBtn.addEventListener('click', renameActiveSession);
  if (deleteBtn) deleteBtn.addEventListener('click', deleteActiveSession);
  if (exportBtn) exportBtn.addEventListener('click', exportSession);
  if (exportAllBtn) exportAllBtn.addEventListener('click', exportAllSessions);
  if (importBtn && importInput) {
    importBtn.addEventListener('click', () => importInput.click());
    importInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) importSession(e.target.files[0]);
      e.target.value = '';
    });
  }
  if (copyBtn) copyBtn.addEventListener('click', copyContext);
  if (copyBtnAlt) copyBtnAlt.addEventListener('click', copyContext);
  if (webllmRows) {
    webllmRows.addEventListener('click', function (ev) {
      var row = ev.target.closest ? ev.target.closest('.webllm-row') : null;
      if (!row) return;
      var base = row.getAttribute('data-base');
      var actEl = ev.target.closest ? ev.target.closest('[data-act]') : null;
      if (actEl) {
        onWebllmRowAction(base, actEl.getAttribute('data-act'));
        return;
      }
      if (ev.target.closest && ev.target.closest('a')) return;
      var rt = webllmRowRuntime[base];
      if (rt && rt.phase === 'ready' && !rt.consent) onWebllmRowAction(base, 'use');
    });
  }
  if (localLlmBtn) localLlmBtn.addEventListener('click', function () {
    var hidden = !webllmPicker || webllmPicker.classList.contains('hidden');
    var header = headerLlmButtonState({
      pickerPresent: !!webllmPicker,
      pickerHidden: hidden,
      uiState: llmUiState
    });
    if (header.action === 'retry') {
      if (!llmSupported) return;
      initWebllmPicker().then(function (ok) {
        if (llmReady || llmLoading) return;
        if (ok) updateLlmUI('idle');
        else if (!webllmPicker) updateLlmUI('idle');
        else updateLlmUI('error', 'Load failed');
      });
      return;
    }
    if (header.action !== 'focus' || hidden) return;
    var row = webllmPicker.querySelector('.webllm-row-active') || webllmPicker;
    if (row.scrollIntoView) row.scrollIntoView({ block: 'nearest' });
    var focusBtn = row.querySelector ? row.querySelector('button:not([disabled])') : null;
    if (!focusBtn) focusBtn = webllmPicker.querySelector('button:not([disabled])');
    if (focusBtn && focusBtn.focus) focusBtn.focus();
  });
  if (netModeOfflineBtn) netModeOfflineBtn.addEventListener('click', function () {
    var stopping = Object.keys(webllmRowRuntime).filter(function (base) {
      var rowState = webllmRowRuntime[base];
      return rowState && rowState.downloading;
    });
    writeNetMode('offline-only');
    webllmDownloadCancelled = stopping.length > 0;
    if (!stopping.length) {
      renderNetMode();
      renderWebllmRows();
      return;
    }
    Promise.all(stopping.map(function (base) { return stopWebllmDownload(base); })).then(function () {
      if (localLlmStatus) localLlmStatus.textContent = 'Download cancelled.';
      renderNetMode();
    });
  });
  if (netModeNetworkBtn) netModeNetworkBtn.addEventListener('click', function () {
    webllmDownloadCancelled = false;
    writeNetMode('network-on');
    renderNetMode();
    renderWebllmRows();
  });
  window.addEventListener('online', function () { renderNetMode(); renderWebllmRows(); });
  window.addEventListener('offline', function () { renderNetMode(); renderWebllmRows(); });
  if (localBackendBtn) localBackendBtn.addEventListener('click', () => {
    if (backendSettings) backendSettings.classList.toggle('hidden');
  });
  if (localServerPresetsEl) {
    localServerPresetsEl.addEventListener('click', function (ev) {
      var btn = ev.target.closest ? ev.target.closest('[data-preset]') : null;
      if (!btn) return;
      selectLocalServerPreset(btn.getAttribute('data-preset'));
    });
  }
  if (backendConnectBtn) backendConnectBtn.addEventListener('click', connectBackend);
  if (backendDisconnectBtn) backendDisconnectBtn.addEventListener('click', disconnectBackend);
  if (encryptBtn) encryptBtn.addEventListener('click', enableEncryption);

  if (unlockBtn) unlockBtn.addEventListener('click', tryUnlock);
  if (unlockPassphrase) {
    unlockPassphrase.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') tryUnlock();
    });
  }

  // CHAT-VOICE-CHOICE-1: visible read-aloud control on the chat page.
  const readAloudToggle = document.getElementById('read-aloud-toggle');
  const readAloudVoice = document.getElementById('read-aloud-voice');
  const readAloudStatus = document.getElementById('read-aloud-status');
  const VOICE_LABELS = { 'auto': 'Auto', 'en-gb-male': 'British Male (Composed)', 'en-gb-female': 'British Female (Clear)' };

  function currentVoiceLabel() {
    if (voiceSettings.voiceName) return voiceSettings.voiceName;
    return VOICE_LABELS[voiceSettings.voicePreset] || 'Auto';
  }

  // Leaving British Male (Composed) restores default pitch/rate when they are still the male tuning.
  function retuneForPreset(previousPreset, nextPreset) {
    if (nextPreset === 'en-gb-male') {
      voiceSettings.pitch = BRITISH_MALE_TUNING.pitch;
      voiceSettings.rate = BRITISH_MALE_TUNING.rate;
      return;
    }
    if (previousPreset === 'en-gb-male'
        && Math.abs(voiceSettings.pitch - BRITISH_MALE_TUNING.pitch) < 0.001
        && Math.abs(voiceSettings.rate - BRITISH_MALE_TUNING.rate) < 0.001) {
      voiceSettings.pitch = 1.0;
      voiceSettings.rate = 1.0;
    }
  }

  function renderReadAloudBar() {
    const on = voiceSettings.enabled === true;
    if (readAloudToggle) {
      readAloudToggle.setAttribute('aria-pressed', on ? 'true' : 'false');
      readAloudToggle.textContent = on ? 'On' : 'Off';
    }
    if (readAloudVoice) readAloudVoice.value = voiceSettings.voicePreset || 'auto';
    if (readAloudStatus) {
      let line = on
        ? 'Read-aloud is on. New replies are spoken in the ' + currentVoiceLabel() + ' voice.'
        : 'Read-aloud is off. Turn it on to hear replies.';
      if (!on && voiceSettings.voicePreset && voiceSettings.voicePreset !== 'auto') {
        line = 'Read-aloud is off. ' + currentVoiceLabel() + ' is selected; turn read-aloud on to hear it.';
      }
      if (!window.speechSynthesis) line = 'Read-aloud is not available in this browser.';
      readAloudStatus.textContent = line;
    }
    const enabledEl = document.getElementById('tts-enabled');
    if (enabledEl && !document.getElementById('voice-settings-overlay')?.classList.contains('active')) enabledEl.checked = on;
  }

  function stopSpeaking() {
    try { if (window.speechSynthesis) window.speechSynthesis.cancel(); } catch (e) {}
  }

  if (readAloudToggle) {
    readAloudToggle.addEventListener('click', () => {
      const turnOn = !(voiceSettings.enabled === true);
      voiceSettings.enabled = turnOn;
      voiceSettings.readAloudChoice = turnOn ? 'on' : 'off';
      saveSettings();
      if (!turnOn) stopSpeaking();
      renderReadAloudBar();
      if (turnOn && window.speechSynthesis) speak('Read-aloud is on. Voice: ' + currentVoiceLabel() + '.');
    });
  }
  if (readAloudVoice) {
    readAloudVoice.addEventListener('change', () => {
      const preset = readAloudVoice.value;
      const previous = voiceSettings.voicePreset;
      voiceSettings.voicePreset = VOICE_PRESETS.indexOf(preset) === -1 ? 'auto' : preset;
      voiceSettings.voiceName = '';
      retuneForPreset(previous, voiceSettings.voicePreset);
      normalizeVoiceSettings();
      saveSettings();
      renderReadAloudBar();
    });
  }
  document.getElementById('read-aloud-more')?.addEventListener('click', () => {
    syncUIFromSettings();
    voiceOverlay?.classList.add('active');
  });
  document.getElementById('read-aloud-test')?.addEventListener('click', () => {
    if (!window.speechSynthesis) return;
    speakWithSettings(VOICE_TEST_LINE, {
      pitch: voiceSettings.pitch, rate: voiceSettings.rate, volume: voiceSettings.volume,
      voicePreset: readAloudVoice ? readAloudVoice.value : voiceSettings.voicePreset,
      voiceName: voiceSettings.voiceName || ''
    });
  });

  const voiceOverlay = document.getElementById('voice-settings-overlay');
  if (voiceSettingsBtn) {
    voiceSettingsBtn.addEventListener('click', () => {
      syncUIFromSettings();
      voiceOverlay?.classList.add('active');
    });
  }
  document.getElementById('voice-save')?.addEventListener('click', () => {
    applyVoiceSettingsFromUI();
    voiceOverlay?.classList.remove('active');
    if (!voiceSettings.enabled) stopSpeaking();
    renderReadAloudBar();
    if (voiceSettings.enabled) speak('Voice settings saved. Thunder ready.');
  });
  document.getElementById('voice-cancel')?.addEventListener('click', () => {
    voiceOverlay?.classList.remove('active');
    syncUIFromSettings();
  });

  let panelPreset = 'auto';
  document.getElementById('voice-preset')?.addEventListener('change', (e) => {
    const nameEl = document.getElementById('voice-name');
    if (nameEl) nameEl.value = '';
    const previousPanelPreset = panelPreset;
    panelPreset = e.target.value;
    if (e.target.value !== 'en-gb-male') {
      const pitchEl = document.getElementById('voice-pitch');
      const rateEl = document.getElementById('voice-rate');
      if (previousPanelPreset === 'en-gb-male' && pitchEl && rateEl
          && Math.abs(parseFloat(pitchEl.value) - BRITISH_MALE_TUNING.pitch) < 0.001
          && Math.abs(parseFloat(rateEl.value) - BRITISH_MALE_TUNING.rate) < 0.001) {
        pitchEl.value = 1.0; document.getElementById('pitch-value').textContent = pitchEl.value;
        rateEl.value = 1.0; document.getElementById('rate-value').textContent = rateEl.value;
      }
      return;
    }
    const pitchEl = document.getElementById('voice-pitch');
    const rateEl = document.getElementById('voice-rate');
    if (pitchEl) { pitchEl.value = BRITISH_MALE_TUNING.pitch; document.getElementById('pitch-value').textContent = pitchEl.value; }
    if (rateEl) { rateEl.value = BRITISH_MALE_TUNING.rate; document.getElementById('rate-value').textContent = rateEl.value; }
  });

  document.getElementById('voice-test')?.addEventListener('click', () => {
    if (!window.speechSynthesis) return;
    const num = (id, fallback) => { const el = document.getElementById(id); const n = el ? parseFloat(el.value) : NaN; return isFinite(n) ? n : fallback; };
    speakWithSettings(VOICE_TEST_LINE, {
      pitch: num('voice-pitch', voiceSettings.pitch),
      rate: num('voice-rate', voiceSettings.rate),
      volume: num('voice-volume', voiceSettings.volume),
      voicePreset: document.getElementById('voice-preset')?.value || 'auto',
      voiceName: document.getElementById('voice-name')?.value || ''
    });
  });

  ['voice-pitch', 'voice-rate', 'voice-volume'].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('input', () => {
      const valId = id === 'voice-pitch' ? 'pitch-value' : id === 'voice-rate' ? 'rate-value' : 'voice-volume-value';
      const valEl = document.getElementById(valId);
      if (valEl) valEl.textContent = el.value;
    });
  });

  document.addEventListener('rt-chrome-i18n', async function () {
    applyChatSurfaceDir();
    applyWebllmStaticCopy();
    renderLocalServerPresets();
    renderNetMode();
    renderWebllmRows();
    updatePathBadge();
    setBackendUI(backendEnabled);
    if (!llmProbed || llmLoading) return;
    if (!llmSupported) {
      var cap = await detectLocalLlmSupport();
      updateLlmUI('unsupported', cap.reason);
    } else if (llmReady) updateLlmUI('ready');
    else if (webllmPickerReady) updateLlmUI('idle');
  });

  function setLockedAppInert(locked) {
    var app = document.querySelector('main');
    if (!app) return;
    if (locked) app.setAttribute('inert', '');
    else app.removeAttribute('inert');
  }

  // ─── Init ─────────────────────────────────────────────────────────────────
  window.addEventListener('DOMContentLoaded', async () => {
    loadSettings();
    renderReadAloudBar();
    renderLocalServerPresets();
    renderNetMode();

    // Check if store is encrypted
    if (isStoreEncrypted()) {
      isEncrypted = true;
      updateEncryptIndicator();
      cryptoKey = null;
      cryptoSalt = null;
      if (unlockOverlay) unlockOverlay.classList.add('active');
      setLockedAppInert(true);
      // Wait for user to unlock — do not load plain store
      return;
    }

    await loadStore();
    refreshSessionSelect();
    renderHistory();
    warnIfPlaintextUnderFlag();
    await postLoadInit();
  });

  // UNLOCK-INIT-1: the post-load tail runs once, after a plain load or after a
  // successful unlock. The guard is set before any await; nothing is stored.
  var postLoadInitStarted = false;
  async function postLoadInit() {
    if (postLoadInitStarted) return;
    postLoadInitStarted = true;
    initSpeechRecognition();

    const cap = await detectLocalLlmSupport();
    llmSupported = cap.supported;
    webllmPhonePath = cap.phone === true;
    llmProbed = true;
    if (!llmSupported) updateLlmUI('unsupported', cap.reason);
    else {
      if (localLlmBtn) localLlmBtn.disabled = true;
      var pickerOk = await initWebllmPicker();
      if (!llmReady && !llmLoading) {
        if (pickerOk) updateLlmUI('idle');
        else if (!webllmPicker) updateLlmUI('idle');
        else updateLlmUI('error', 'Load failed');
      }
    }
    applyChatSurfaceDir();

    if (backendSettings) backendSettings.classList.add('hidden');
    setBackendUI(false);

    if (window.speechSynthesis) {
      window.speechSynthesis.getVoices();
      window.speechSynthesis.onvoiceschanged = () => window.speechSynthesis.getVoices();
    }

    console.log('[Ra-Thor chat.js] v14.18.0 — Optional Passphrase Encryption ready ⚡️');
  }
})();
