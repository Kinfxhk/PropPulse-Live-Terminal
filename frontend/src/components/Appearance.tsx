import { useEffect, useState } from "react";
import { Sun, Moon, Contrast } from "lucide-react";

const choices = [
  ["light", "macOS 白", Sun],
  ["dark", "macOS 黑", Moon],
  ["proton", "Proton 灰", Contrast],
] as const;

type ThemeKey = (typeof choices)[number][0];

function isValidTheme(v: string | null | undefined): v is ThemeKey {
  return v === "light" || v === "dark" || v === "proton";
}

export function Appearance() {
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
    <div className="segments appearance" role="group" aria-label="外觀">
      {choices.map(([key, label, Icon]) => (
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
      ))}
    </div>
  );
}
