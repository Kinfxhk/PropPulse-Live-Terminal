export type UILang = "zh" | "en";

const STORAGE_KEY = "proppulse.lang";

export function readStoredLang(fallback: UILang = "zh"): UILang {
  try {
    const v = localStorage.getItem(STORAGE_KEY);
    if (v === "en" || v === "zh") return v;
  } catch {
    // ignore
  }
  return fallback;
}

export function saveStoredLang(lang: UILang): void {
  try {
    localStorage.setItem(STORAGE_KEY, lang);
  } catch {
    // ignore
  }
}

/** Concise bilingual helper: returns Traditional Chinese when lang === 'zh', English when lang === 'en'. */
export function bi(lang: UILang, zh: string, en: string): string {
  return lang === "en" ? en : zh;
}
