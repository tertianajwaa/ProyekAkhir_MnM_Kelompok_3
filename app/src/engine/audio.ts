import { SettingsData } from '../types/signa';

let audioCtx: AudioContext | null = null;

export function playBeep(freq = 880, ms = 140): void {
  try {
    const AudioCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    audioCtx = audioCtx || new AudioCtor();
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(0.14, audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + ms / 1000);
    osc.connect(gain).connect(audioCtx.destination);
    osc.start();
    osc.stop(audioCtx.currentTime + ms / 1000);
  } catch {
    /* ignore audio context restrictions */
  }
}

export const hasSpeechSynthesis = typeof window !== 'undefined' && 'speechSynthesis' in window;

export function getSortedVoices(): SpeechSynthesisVoice[] {
  if (!hasSpeechSynthesis) return [];
  const all = window.speechSynthesis.getVoices();
  const idVoices = all.filter((v) => /^id/i.test(v.lang));
  const otherVoices = all.filter((v) => !/^id/i.test(v.lang));
  return [...idVoices, ...otherVoices];
}

function resolveVoice(
  settings: SettingsData,
  voices: SpeechSynthesisVoice[]
): SpeechSynthesisVoice | undefined {
  if (settings.namaSuara) {
    const byName = voices.find((v) => v.name === settings.namaSuara);
    if (byName) return byName;
  }
  return voices.find((v) => /^id/i.test(v.lang));
}

interface QueuedSpeechItem {
  text: string;
  settings: SettingsData;
  voices: SpeechSynthesisVoice[];
}

export class SpeechQueueManager {
  private queue: QueuedSpeechItem[] = [];
  private speaking = false;
  private watchdogId: number | null = null;
  private generation = 0;

  get pendingCount(): number {
    return this.queue.length + (this.speaking ? 1 : 0);
  }

  enqueue(
    text: string,
    settings: SettingsData,
    voices: SpeechSynthesisVoice[],
    force = false
  ): void {
    const clean = text.trim();
    if (!hasSpeechSynthesis || !clean) return;
    if (!settings.suara && !force) return;

    // Batasi antrean maksimal 12 item agar memori & lag audio tetap terkendali
    if (this.queue.length >= 12) {
      this.queue.shift();
    }
    this.queue.push({ text: clean, settings: { ...settings }, voices });
    if (!this.speaking) {
      this.pump();
    }
  }

  speakImmediate(
    text: string,
    settings: SettingsData,
    voices: SpeechSynthesisVoice[],
    force = false
  ): void {
    const clean = text.trim();
    if (!hasSpeechSynthesis || !clean) return;
    if (!settings.suara && !force) return;

    this.clear();
    this.queue.push({ text: clean, settings: { ...settings }, voices });
    this.pump();
  }

  clear(): void {
    this.generation++;
    this.queue = [];
    this.speaking = false;
    if (this.watchdogId !== null) {
      window.clearTimeout(this.watchdogId);
      this.watchdogId = null;
    }
    if (hasSpeechSynthesis) {
      try {
        window.speechSynthesis.cancel();
      } catch {
        /* ignore */
      }
    }
  }

  private pump(): void {
    if (!hasSpeechSynthesis) {
      this.speaking = false;
      this.queue = [];
      return;
    }
    const next = this.queue.shift();
    if (!next) {
      this.speaking = false;
      return;
    }

    this.speaking = true;
    const gen = this.generation;
    const utter = new SpeechSynthesisUtterance(next.text);
    utter.lang = 'id-ID';

    // jika antrean menumpuk
    const catchUpBoost = this.queue.length >= 2 ? 0.15 : this.queue.length === 1 ? 0.05 : 0;
    utter.rate = Math.min(1.6, Math.max(0.5, next.settings.kecepatan + catchUpBoost));

    const chosen = resolveVoice(next.settings, next.voices);
    if (chosen) utter.voice = chosen;

    const finish = () => {
      if (this.watchdogId !== null) {
        window.clearTimeout(this.watchdogId);
        this.watchdogId = null;
      }
      if (gen !== this.generation) return;
      this.speaking = false;
      this.pump();
    };

    utter.onend = finish;
    utter.onerror = finish;

    // Watchdog anti-macet (perkiraan durasi baca + buffer 4 detik)
    const estMs = Math.max(3500, Math.min(18000, next.text.length * 140 + 3500));
    this.watchdogId = window.setTimeout(() => {
      if (gen !== this.generation) return;
      try {
        window.speechSynthesis.cancel();
      } catch {
        /* ignore */
      }
      finish();
    }, estMs);

    try {
      window.speechSynthesis.speak(utter);
    } catch {
      finish();
    }
  }
}

export const speechQueue = new SpeechQueueManager();

export function speakText(
  text: string,
  settings: SettingsData,
  voices: SpeechSynthesisVoice[],
  force = false
): void {
  speechQueue.speakImmediate(text, settings, voices, force);
}
