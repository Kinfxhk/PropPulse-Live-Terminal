import { useEffect, useState } from "react";
import { Sun, Moon, Contrast } from "lucide-react";
import { bi, type UILang } from "../i18n";

const choices = [
  ["light", "macOS 白", "macOS Light", Sun],
  ["dark", "macOS 黑", "macOS Dark", Moon],
  ["proton", "Proton 灰", "Proton Gray", Contrast],
] as const;

type ThemeKey = (typeof choices)[number][0];

function isValidTheme(v: string | null | undefined): v is ThemeKey {
  return v === "light" || v === "dark" || v === "proton";
}

export function Appearance({ lang = "zh" }: { lang?: UILang }) {
  const [theme, setTheme] = useState<string>(() => document.documentElement.dataset.theme || "light");

  // Sync theme across browser tabs + follow OS color-scheme when no manual preference is saved
  useEffect(() => {
    const onStorage = (e: StorageEvent) => {
      if (e.key === "proppulse.theme" && isValidTheme(e.newValue)) {
        document.documentElement.dataset.theme = e.newValue;
        setTheme(e.newValue);
      }
    };
    const mq = window.matchMedia?.("(prefers-color-scheme: dark)");
    const onMedia = (e: MediaQueryListEvent) => {
      let saved: string | null = null;
      try {
        saved = localStorage.getItem("proppulse.theme");
      } catch {
        // ignore
      }
      if (!isValidTheme(saved)) {
        const next: ThemeKey = e.matches ? "dark" : "light";
        document.documentElement.dataset.theme = next;
        setTheme(next);
      }
    };
    window.addEventListener("storage", onStorage);
    mq?.addEventListener?.("change", onMedia);
    return () => {
      window.removeEventListener("storage", onStorage);
      mq?.removeEventListener?.("change", onMedia);
    };
  }, []);

  return (
    <div className="segments appearance" role="group" aria-label={bi(lang, "外觀", "Appearance")}>
      {choices.map(([key, zhLabel, enLabel, Icon]) => {
        const label = bi(lang, zhLabel, enLabel);
        return (
          <button
            key={key}
            type="button"
            title={label}
            aria-label={label}
            aria-pressed={theme === key}
            onClick={() => {
              document.documentElement.dataset.theme = key;
              setTheme(key);
              try {
                localStorage.setItem("proppulse.theme", key);
              } catch {
                // Session only
              }
            }}
          >
            <Icon aria-hidden size={15} />
          </button>
        );
      })}
    </div>
  );
}
