// The preset voices VieNeu-TTS ships (voices_v3_turbo.json): a speaker embedding and a few
// seconds of reference audio codes each. The model reads in any of them.

/** The voice VieNeu-TTS reads with by default. */
export const DEFAULT_VOICE = 'Hải Đăng';

export interface VoiceInfo {
  name: string;
  /** "Nam · Bắc · Phong cách tự nhiên" */
  description: string;
  gender: 'male' | 'female' | '';
  /** "Bắc", "Trung", "Nam" */
  region: string;
}

/** The preset voices, VieNeu's featured ones first. Loads a 180 KB table the first time. */
export async function listVoices(): Promise<VoiceInfo[]> {
  const { presets } = (await import('./assets/voices.json')).default as {
    presets: Record<string, { description?: string; gender?: string; region?: string; featured?: number }>;
  };
  return Object.entries(presets)
    .map(([name, p], i) => ({ name, p, order: p.featured ?? 1000 + i }))
    .sort((a, b) => a.order - b.order)
    .map(({ name, p }) => ({
      name,
      description: p.description ?? '',
      gender: p.gender === 'male' || p.gender === 'female' ? p.gender : '',
      region: p.region ?? '',
    }));
}
